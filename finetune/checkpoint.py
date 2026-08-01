import os
from pathlib import Path

import torch

from finetune.config import FinetuneConfig
from finetune.heads import build_head
from finetune.model import CellWorldFinetuneModel
from finetune.tasks import TaskState, task_from_state


CHECKPOINT_SCHEMA_VERSION = 1


def save_finetuned_checkpoint(
    path,
    *,
    model,
    architecture,
    config,
    task,
    epoch,
    metrics,
):
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "architecture": architecture,
        "finetune_config": config.to_dict(),
        "task_state": task.state.to_dict(),
        "tuning": {"mode": model.tuning_mode, "last_k": model.last_k},
        "best_epoch": epoch,
        "best_metrics": metrics,
    }
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, output)


def load_finetuned_checkpoint(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported finetune checkpoint schema: "
            f"{payload['schema_version']}"
        )
    config = FinetuneConfig(**payload["finetune_config"])
    task = task_from_state(TaskState.from_dict(payload["task_state"]))
    head = build_head(
        payload["architecture"]["model"]["embed_dim"],
        task.output_dim,
        config.head_type,
        config.hidden_dim,
        config.dropout,
    )
    model = CellWorldFinetuneModel.from_architecture(
        payload["architecture"], head
    )
    model.configure_tuning(
        payload["tuning"]["mode"], payload["tuning"]["last_k"]
    )
    model.load_state_dict(payload["model"])
    return model.to(device).eval(), task, config, payload
