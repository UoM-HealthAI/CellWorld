import glob
import json
import math
import os
import random
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

import masking
from data.dataset import STDataset, collate_stack
from data.tokenizer import Tokenizer
from model.cellworld import CellWorld


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def is_main() -> bool:
    return get_rank() == 0


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cosine_with_warmup(step: int, warmup: int, total: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def ema_tau(step: int, total: int, t0: float, t1: float) -> float:
    return t0 + (t1 - t0) * min(1.0, step / max(1, total))


def _resolve_slide_dirs(patterns) -> list:
    """Each pattern is a glob under a slide-dir root. Returns sorted list of slide dirs
    (parent of meta.json). Supports patterns ending in meta.json, in a slide dir, or a
    parent dir containing slide subdirs."""
    out = set()
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            pp = Path(p)
            if pp.is_file() and pp.name == "meta.json":
                out.add(str(pp.parent))
            elif pp.is_dir() and (pp / "meta.json").exists():
                out.add(str(pp))
            elif pp.is_dir():
                for m in pp.rglob("meta.json"):
                    out.add(str(m.parent))
    return sorted(out)


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self._setup_dist()
        seed_everything(int(self.cfg.training.seed))
        self._setup_paths()
        self._setup_data()
        self._setup_model()
        self._setup_optim()
        self._setup_logging()

    def _setup_dist(self):
        if "LOCAL_RANK" in os.environ:
            self.local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(self.local_rank)
            dist.init_process_group("nccl")
        else:
            self.local_rank = 0
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")

    def _setup_paths(self):
        resume = self.cfg.training.get("resume")
        if resume:
            self.out_dir = Path(resume).resolve().parent.parent
        else:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            exp = self.cfg.get("exp_name")
            group = self.cfg.logging.get("group")
            name = f"{ts}_{exp}" if exp else ts
            base = Path(self.cfg.output.save_dir) / group if group else Path(self.cfg.output.save_dir)
            self.out_dir = base / name
        if is_main():
            (self.out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            (self.out_dir / "logs").mkdir(parents=True, exist_ok=True)
            if not resume:
                OmegaConf.save(self.cfg, self.out_dir / "config.yaml")

    def _setup_data(self):
        tk = Tokenizer()
        self.cfg.vocab.gene_vocab_size = tk.gene_vocab_size
        self.cfg.vocab.organ_vocab_size = tk.organ_vocab_size
        self.cfg.vocab.platform_vocab_size = tk.platform_vocab_size
        self.cfg.vocab.gene_pad_id = tk.pad_token_id

        self.masker = masking.build(self.cfg.masking)

        slide_paths = _resolve_slide_dirs(self.cfg.data.slide_paths)
        if is_main():
            print(f"[data] {len(slide_paths)} slides resolved from {list(self.cfg.data.slide_paths)}")
        max_len = self.cfg.model.gene_encoder.max_len
        self.dataset = STDataset(
            slide_paths=slide_paths,
            tokenizer=tk,
            patch_size=self.cfg.data.patch_size,
            max_len=max_len,
            oversample=self.cfg.data.oversample,
            seed_base=self.cfg.training.seed,
            target_cells_per_subslide=self.cfg.data.get("target_cells_per_subslide", 0),
            masker=self.masker,
            target_partial_keep_ratio=self.cfg.data.get("target_partial_keep_ratio", 0.25),
        )

        self.sampler = DistributedSampler(self.dataset, shuffle=True, drop_last=True) if is_dist() else None
        self.loader = DataLoader(
            self.dataset,
            batch_size=self.cfg.training.batch_size,
            shuffle=(self.sampler is None),
            sampler=self.sampler,
            num_workers=self.cfg.training.num_workers,
            collate_fn=collate_stack,
            pin_memory=True,
        )

        val_paths = _resolve_slide_dirs(self.cfg.data.get("val_slide_paths") or [])
        if val_paths and is_main():
            print(f"[data] {len(val_paths)} val slides resolved")

        self.val_dataset = STDataset(
            slide_paths=val_paths,
            tokenizer=tk,
            patch_size=self.cfg.data.patch_size,
            max_len=max_len,
            oversample=self.cfg.data.get("val_oversample", 1),
            seed_base=self.cfg.training.seed + 1,
            target_cells_per_subslide=self.cfg.data.get("target_cells_per_subslide", 0),
            masker=self.masker,
            target_partial_keep_ratio=self.cfg.data.get("target_partial_keep_ratio", 0.25),
        ) if val_paths else None

        self.val_sampler = (
            DistributedSampler(self.val_dataset, shuffle=False, drop_last=False)
            if (self.val_dataset is not None and is_dist()) else None
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.cfg.training.batch_size,
            shuffle=False,
            sampler=self.val_sampler,
            num_workers=self.cfg.training.num_workers,
            collate_fn=collate_stack,
            pin_memory=True,
        ) if self.val_dataset is not None else None

    def _setup_model(self):
        model = CellWorld(self.cfg).to(self.device)
        if is_dist():
            model = DDP(model, device_ids=[self.local_rank])
        self.model = model

    def _bare(self):
        return self.model.module if is_dist() else self.model

    def _setup_optim(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optim = torch.optim.AdamW(
            params,
            lr=self.cfg.training.learning_rate,
            weight_decay=self.cfg.training.weight_decay,
        )
        self.accum = max(1, int(self.cfg.training.get("gradient_accumulation_steps", 1)))
        steps_per_epoch = len(self.loader) // self.accum
        self.step_based = int(self.cfg.training.get("total_steps", 0)) > 0
        if self.step_based:
            self.total_steps = int(self.cfg.training.total_steps)
            self.warmup_steps = int(self.cfg.training.warmup_steps)
            self.epochs = (self.total_steps + steps_per_epoch - 1) // steps_per_epoch
        else:
            self.epochs = self.cfg.training.epochs
            self.total_steps = self.epochs * steps_per_epoch
            self.warmup_steps = self.cfg.training.warmup_epochs * steps_per_epoch

        self.start_epoch, self.start_step, self.best_val = 0, 0, float("inf")
        resume = self.cfg.training.get("resume")
        if resume:
            blob = torch.load(resume, map_location="cpu", weights_only=False)
            self._bare().load_state_dict(blob["model"])
            self.optim.load_state_dict(blob["optim"])
            self.start_epoch = blob["epoch"]
            self.start_step = blob["step"]
            self.best_val = blob.get("best_val", float("inf"))
            if is_main():
                print(f"[resume] {resume} | epoch={self.start_epoch} step={self.start_step} best_val={self.best_val:.4f}")

    def _setup_logging(self):
        self.log_f = open(self.out_dir / "logs" / "train.jsonl", "a") if is_main() else None

    def train(self):
        step = self.start_step
        val_every = int(self.cfg.output.val_every)
        save_every = int(self.cfg.output.save_every)
        epoch = self.start_epoch
        done = False

        for epoch in range(self.start_epoch, self.epochs):
            if done:
                break
            self.dataset.set_epoch(epoch)

            if self.sampler is not None:
                self.sampler.set_epoch(epoch)

            self.model.train()
            iterator = tqdm(self.loader, desc=f"epoch {epoch}", dynamic_ncols=True) \
                if is_main() else self.loader
            buffer = []
            for batch in iterator:
                buffer.append(batch)
                if len(buffer) == self.accum:
                    step, loss_val, lr_val = self._train_step(buffer, step, epoch)
                    buffer = []
                    if is_main():
                        iterator.set_postfix(step=step, loss=f"{loss_val:.4f}", lr=f"{lr_val:.2e}")

                    if self.step_based:
                        if (self.val_loader is not None and val_every
                                and step % val_every == 0):
                            val_loss = self._validate(step, epoch)
                            if is_main() and val_loss is not None and val_loss < self.best_val:
                                self.best_val = val_loss
                                self._save_ckpt(epoch + 1, step, val_loss, tag="best")
                        if is_main() and save_every and step % save_every == 0:
                            self._save_ckpt(epoch + 1, step, None, tag="step")
                        if step >= self.total_steps:
                            done = True
                            break

            if not self.step_based:
                val_loss = None
                if (self.val_loader is not None and val_every
                        and (epoch + 1) % val_every == 0):
                    val_loss = self._validate(step, epoch)

                if is_main():
                    if val_loss is not None and val_loss < self.best_val:
                        self.best_val = val_loss
                        self._save_ckpt(epoch + 1, step, val_loss, tag="best")
                    if (epoch + 1) % save_every == 0 or epoch == self.epochs - 1:
                        self._save_ckpt(epoch + 1, step, val_loss, tag="epoch")

        if self.step_based and is_main():
            self._save_ckpt(epoch + 1, step, None, tag="final")

        if self.log_f:
            self.log_f.close()

        if is_dist():
            dist.destroy_process_group()

    def _train_step(self, batches, step, epoch):
        accum = len(batches)
        lr = cosine_with_warmup(step, self.warmup_steps, self.total_steps, self.cfg.training.learning_rate)
        for pg in self.optim.param_groups:
            pg["lr"] = lr
        self.optim.zero_grad(set_to_none=True)

        amp_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[self.cfg.training.precision]
        autocast_enabled = self.device.type == "cuda" and amp_dtype != torch.float32
        loss_sum = 0.0
        for i, batch in enumerate(batches):
            batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            sync = (i == accum - 1)
            ctx = self.model.no_sync() if (is_dist() and not sync) else nullcontext()
            with ctx:
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=amp_dtype,
                    enabled=autocast_enabled,
                ):
                    out = self.model(batch)
                    loss = out["loss"] / accum
                loss.backward()

            loss_sum += float(loss.item()) * accum

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.cfg.training.grad_clip,
        )
        self.optim.step()

        tau = ema_tau(step, self.total_steps, self.cfg.training.ema_start, self.cfg.training.ema_end)
        self._bare().ema_update(tau)

        loss_val = loss_sum / accum

        if is_main():
            rec = {
                "step": step,
                "epoch": epoch,
                "train_loss": loss_val,
                "lr": lr,
            }
            self.log_f.write(json.dumps(rec) + "\n")
            self.log_f.flush()

        return step + 1, loss_val, lr

    @torch.no_grad()
    def _validate(self, step, epoch):
        self.val_dataset.set_epoch(epoch)
        self.model.eval()

        loss_sum = torch.zeros(1, device=self.device)
        count = torch.zeros(1, device=self.device)

        amp_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[self.cfg.training.precision]
        autocast_enabled = self.device.type == "cuda" and amp_dtype != torch.float32

        for batch in self.val_loader:
            b = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            bs = batch["coordinates"].shape[0]

            with torch.autocast(
                device_type=self.device.type,
                dtype=amp_dtype,
                enabled=autocast_enabled,
            ):
                output = self.model(b)

            loss_sum += output["loss"] * bs
            count += bs

        if is_dist():
            dist.all_reduce(loss_sum)
            dist.all_reduce(count)

        val_loss = (loss_sum / count).item()
        self.model.train()

        if is_main():
            rec = {
                "step": step,
                "epoch": epoch,
                "val_loss": val_loss,
            }
            self.log_f.write(json.dumps(rec) + "\n")
            self.log_f.flush()
            print(rec)

        return val_loss

    def _save_ckpt(self, epoch, step, val_loss, tag):
        """Write best, periodic step, final, or legacy epoch checkpoints."""
        blob = {
            "epoch": epoch,
            "step": step,
            "model": self._bare().state_dict(),
            "optim": self.optim.state_dict(),
            "config": OmegaConf.to_container(self.cfg, resolve=True),
            "val_loss": val_loss,
            "best_val": self.best_val,
        }
        ckpt_dir = self.out_dir / "checkpoints"
        if tag == "best":
            torch.save(blob, ckpt_dir / "best.pt")
        else:
            filename = {
                "step": f"step_{step}.pt",
                "final": "final.pt",
                "epoch": f"epoch_{epoch}.pt",
            }[tag]
            path = ckpt_dir / filename
            torch.save(blob, path)
            link = ckpt_dir / "last.pt"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(path.name)
