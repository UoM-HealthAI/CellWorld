import json
import math
import os
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, DistributedSampler

from data.tokenizer import Tokenizer
from finetune.checkpoint import save_finetuned_checkpoint
from finetune.data import (
    H5ADPatchDataset,
    collate_finetune,
    h5ad_paths,
    resolve_dataset_root,
)
from finetune.heads import build_head
from finetune.model import CellWorldFinetuneModel
from finetune.tasks import build_task


def _move_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def is_main_process():
    if is_distributed():
        return dist.get_rank() == 0
    rank = os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0"))
    return int(rank) == 0


def _setup_device(device_name):
    if "WORLD_SIZE" not in os.environ and "SLURM_NTASKS" in os.environ:
        os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
        os.environ["RANK"] = os.environ["SLURM_PROCID"]
        os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return torch.device(device_name)

    local_rank = int(os.environ["LOCAL_RANK"])
    requested_device = torch.device(device_name)
    if requested_device.type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = requested_device
        backend = "gloo"
    dist.init_process_group(backend)
    return device


def _bare_model(model):
    return model.module if isinstance(model, DDP) else model


def _mean_train_loss(loss_sum, cell_count, device):
    totals = torch.tensor(
        [loss_sum, cell_count],
        dtype=torch.float64,
        device=device,
    )
    if is_distributed():
        dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()


def _windows(loader, size):
    iterator = iter(loader)
    while True:
        window = list(islice(iterator, size))
        if not window:
            return
        yield window


def _window_cell_count(samples, device):
    local_cell_count = sum(
        sample["targets"].shape[0] * sample["targets"].shape[1]
        for sample in samples
    )
    global_cell_count = torch.tensor(
        local_cell_count,
        dtype=torch.float32,
        device=device,
    )
    if is_distributed():
        dist.all_reduce(global_cell_count)
    return global_cell_count


def _loss_scale(num_cells, global_cell_count, world_size=1):
    """Undo DDP's rank averaging while weighting every cell equally."""
    return num_cells * world_size / global_cell_count


@torch.no_grad()
def evaluate(model, loader, task, device, amp_dtype):
    model.eval()
    raw_outputs = []
    targets = []
    for sample in loader:
        model_batch = _move_batch(sample["model_batch"], device)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype != torch.float32,
        ):
            output = model(model_batch)
        raw_outputs.append(output.flatten(0, 1).float().cpu())
        targets.append(sample["targets"].flatten(0, 1))
    return task.metrics(torch.cat(raw_outputs), torch.cat(targets))


def train(config):
    config.validate()
    device = _setup_device(config.device)
    np.random.seed(config.seed)
    torch.default_generator.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
    tokenizer = Tokenizer()

    data_root = resolve_dataset_root(
        config.data_path, config.dataset_name, config.data_variant
    )
    train_paths = h5ad_paths(data_root / "train")
    val_paths = h5ad_paths(data_root / "val")
    task = build_task(
        config.task, config.dataset_name, train_paths, config.radius_idx
    )

    pretrained = torch.load(
        config.pretrained_ckpt, map_location="cpu", weights_only=False
    )
    embed_dim = int(pretrained["config"]["model"]["embed_dim"])
    max_len = int(
        pretrained["config"]["model"]["gene_encoder"]["max_len"]
    )
    del pretrained
    head = build_head(
        embed_dim,
        task.output_dim,
        config.head_type,
        config.hidden_dim,
        config.dropout,
    )
    model, architecture = CellWorldFinetuneModel.from_pretrained_checkpoint(
        config.pretrained_ckpt, head
    )
    model.configure_tuning(config.tuning_mode)
    model.to(device)
    if is_distributed():
        device_ids = [device.index] if device.type == "cuda" else None
        model = DDP(model, device_ids=device_ids)
    bare_model = _bare_model(model)

    train_dataset = H5ADPatchDataset(
        train_paths,
        tokenizer,
        task,
        patch_size=config.patch_size,
        max_len=max_len,
        spatial_key=config.spatial_key,
        with_targets=True,
        patch_sampler=config.train_sampling,
        sampler_options=config.train_sampling_options,
        seed_base=config.seed,
    )
    val_dataset = H5ADPatchDataset(
        val_paths,
        tokenizer,
        task,
        patch_size=config.patch_size,
        max_len=max_len,
        spatial_key=config.spatial_key,
        with_targets=True,
    )
    train_sampler = (
        DistributedSampler(train_dataset, shuffle=True, drop_last=False)
        if is_distributed()
        else None
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        generator=generator,
        num_workers=config.num_workers,
        collate_fn=collate_finetune,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_finetune,
        pin_memory=device.type == "cuda",
    )

    optimizer = AdamW(
        bare_model.parameter_groups(config.encoder_lr, config.head_lr),
        weight_decay=config.weight_decay,
    )
    steps_per_epoch = math.ceil(
        len(train_loader) / config.gradient_accumulation_steps
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=steps_per_epoch * config.max_epochs,
        eta_min=1e-7,
    )
    amp_dtype = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
    }[config.precision]

    output_dir = (
        Path(config.output_dir)
        / config.task
        / config.dataset_name
        / f"seed{config.seed}"
    )
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
    if is_distributed():
        dist.barrier()
    best_path = output_dir / "best.pt"
    history_path = output_dir / "history.jsonl"
    if is_main_process():
        history_path.write_text("")
    best_metric = None
    bad_epochs = 0
    better = (
        (lambda current, best: current < best)
        if task.monitor_mode == "min"
        else (lambda current, best: current > best)
    )

    for epoch in range(config.max_epochs):
        train_dataset.set_epoch(epoch)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        train_loss_sum = 0.0
        train_cells = 0
        for window in _windows(
            train_loader, config.gradient_accumulation_steps
        ):
            optimizer.zero_grad(set_to_none=True)
            global_cell_count = _window_cell_count(window, device)
            for sample_index, sample in enumerate(window):
                model_batch = _move_batch(sample["model_batch"], device)
                targets = sample["targets"].to(device).flatten(0, 1)
                window_complete = sample_index + 1 == len(window)
                sync_context = nullcontext()
                if isinstance(model, DDP) and not window_complete:
                    sync_context = model.no_sync()
                with sync_context:
                    with torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=amp_dtype != torch.float32,
                    ):
                        raw_outputs = model(model_batch).flatten(0, 1)
                        loss = task.loss(raw_outputs, targets)
                        world_size = (
                            dist.get_world_size()
                            if is_distributed()
                            else 1
                        )
                        scaled_loss = loss * _loss_scale(
                            len(targets),
                            global_cell_count,
                            world_size,
                        )
                    scaled_loss.backward()
                train_loss_sum += loss.detach().item() * len(targets)
                train_cells += len(targets)
            optimizer.step()
            scheduler.step()

        metrics = evaluate(model, val_loader, task, device, amp_dtype)
        record = {
            "epoch": epoch,
            "train_loss": _mean_train_loss(
                train_loss_sum,
                train_cells,
                device,
            ),
            **{f"val_{key}": value for key, value in metrics.items()},
        }
        if is_main_process():
            with history_path.open("a") as history_file:
                history_file.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)

        improved = False
        should_stop = False
        if is_main_process():
            current = metrics[task.monitor]
            if best_metric is None or better(current, best_metric):
                best_metric = current
                bad_epochs = 0
                improved = True
            else:
                bad_epochs += 1
                should_stop = bad_epochs >= config.patience

        if is_distributed():
            decision = torch.tensor(
                [improved, should_stop],
                dtype=torch.int64,
                device=device,
            )
            dist.broadcast(decision, src=0)
            improved = bool(decision[0].item())
            should_stop = bool(decision[1].item())

        if improved and is_main_process():
            save_finetuned_checkpoint(
                best_path,
                model=bare_model,
                architecture=architecture,
                config=config,
                task=task,
                epoch=epoch,
                metrics=metrics,
            )
        if is_distributed():
            dist.barrier()
        if should_stop:
            break

    if is_main_process():
        (output_dir / "summary.json").write_text(
            json.dumps(
                {"checkpoint": str(best_path), "best_metric": best_metric},
                indent=2,
            )
            + "\n"
        )
    if is_distributed():
        dist.barrier()
        dist.destroy_process_group()
    return best_path
