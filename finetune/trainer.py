import json
import math
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from data.tokenizer import Tokenizer
from finetune.checkpoint import save_finetuned_checkpoint
from finetune.data import (
    H5ADPatchDataset,
    collate_single,
    h5ad_paths,
    resolve_dataset_root,
)
from finetune.heads import build_head
from finetune.model import CellWorldFinetuneModel
from finetune.tasks import build_task


def _move_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def _windows(loader, size):
    iterator = iter(loader)
    while True:
        window = list(islice(iterator, size))
        if not window:
            return
        yield window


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
    np.random.seed(config.seed)
    torch.default_generator.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
    device = torch.device(config.device)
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
    model.configure_tuning(config.tuning_mode, config.last_k)
    model.to(device)

    train_dataset = H5ADPatchDataset(
        train_paths,
        tokenizer,
        task,
        patch_size=config.patch_size,
        max_len=max_len,
        spatial_key=config.spatial_key,
        with_targets=True,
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
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        generator=generator,
        num_workers=config.num_workers,
        collate_fn=collate_single,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_single,
        pin_memory=device.type == "cuda",
    )

    optimizer = AdamW(
        model.parameter_groups(config.encoder_lr, config.head_lr),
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
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best.pt"
    history_path = output_dir / "history.jsonl"
    history_path.write_text("")
    best_metric = None
    bad_epochs = 0
    better = (
        (lambda current, best: current < best)
        if task.monitor_mode == "min"
        else (lambda current, best: current > best)
    )

    for epoch in range(config.max_epochs):
        model.train()
        train_loss_sum = 0.0
        train_cells = 0
        for window in _windows(
            train_loader, config.gradient_accumulation_steps
        ):
            optimizer.zero_grad(set_to_none=True)
            window_cells = sum(
                sample["targets"].shape[1] for sample in window
            )
            for sample in window:
                model_batch = _move_batch(sample["model_batch"], device)
                targets = sample["targets"].to(device).flatten(0, 1)
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_dtype != torch.float32,
                ):
                    raw_outputs = model(model_batch).flatten(0, 1)
                    loss = task.loss(raw_outputs, targets)
                    scaled_loss = loss * len(targets) / window_cells
                scaled_loss.backward()
                train_loss_sum += loss.detach().item() * len(targets)
                train_cells += len(targets)
            optimizer.step()
            scheduler.step()

        metrics = evaluate(model, val_loader, task, device, amp_dtype)
        record = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_cells,
            **{f"val_{key}": value for key, value in metrics.items()},
        }
        with history_path.open("a") as history_file:
            history_file.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

        current = metrics[task.monitor]
        if best_metric is None or better(current, best_metric):
            best_metric = current
            bad_epochs = 0
            save_finetuned_checkpoint(
                best_path,
                model=model,
                architecture=architecture,
                config=config,
                task=task,
                epoch=epoch,
                metrics=metrics,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break

    (output_dir / "summary.json").write_text(
        json.dumps(
            {"checkpoint": str(best_path), "best_metric": best_metric},
            indent=2,
        )
        + "\n"
    )
    return best_path
