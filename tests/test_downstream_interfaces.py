from dataclasses import fields
from pathlib import Path

import torch

from finetune.config import FinetuneConfig
from finetune import metrics as finetune_metrics
from probe.config import ProbeConfig
from probe import metrics as probe_metrics


def test_probe_and_finetune_have_parallel_core_modules():
    root = Path(__file__).resolve().parent.parent
    core_modules = {
        "config.py",
        "data.py",
        "metrics.py",
        "model.py",
        "run.py",
        "tasks.py",
        "trainer.py",
    }

    assert core_modules <= {
        path.name for path in (root / "probe").glob("*.py")
    }
    assert core_modules <= {
        path.name for path in (root / "finetune").glob("*.py")
    }


def test_probe_and_finetune_share_user_facing_data_fields():
    common_fields = {
        "pretrained_ckpt",
        "data_path",
        "data_variant",
        "dataset_name",
        "task",
        "target_key",
        "output_dir",
        "spatial_key",
        "patch_size",
        "device",
        "seed",
    }

    assert common_fields <= {item.name for item in fields(ProbeConfig)}
    assert common_fields <= {item.name for item in fields(FinetuneConfig)}


def test_probe_and_finetune_share_metric_definitions():
    outputs = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    targets = torch.tensor([0, 1, 0])

    assert probe_metrics.accuracy(outputs, targets) == (
        finetune_metrics.accuracy(outputs, targets)
    )
    assert probe_metrics.macro_f1(outputs, targets, 2) == (
        finetune_metrics.macro_f1(outputs, targets, 2)
    )
