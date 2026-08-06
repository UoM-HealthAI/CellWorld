from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


TASKS = {"annotation", "region_prediction", "niche_prediction"}
TUNING_MODES = {"head_only", "full"}
HEAD_TYPES = {"linear", "mlp"}
TRAIN_SAMPLING_MODES = {"hilbert", "knn"}


@dataclass
class FinetuneConfig:
    pretrained_ckpt: str = ""
    data_path: str = ""
    data_variant: str = "hvg"
    dataset_name: str = ""
    task: str = "annotation"
    output_dir: str = "output/finetune"

    spatial_key: str = "spatial"
    train_sampling: str = "hilbert"
    train_sampling_options: dict = field(default_factory=dict)
    patch_size: int = 4096
    radius_idx: int = 3

    tuning_mode: str = "full"
    head_type: str = "linear"
    hidden_dim: int = 256
    dropout: float = 0.1

    encoder_lr: float = 1e-5
    head_lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 50
    patience: int = 5
    gradient_accumulation_steps: int = 1

    device: str = "cuda"
    precision: str = "bf16"
    num_workers: int = 0
    seed: int = 42

    def validate(self):
        for name in ("pretrained_ckpt", "data_path", "dataset_name"):
            if not getattr(self, name):
                raise ValueError(f"{name} is required")
        if self.task not in TASKS:
            raise ValueError(f"unknown task: {self.task}")
        if self.tuning_mode not in TUNING_MODES:
            raise ValueError(f"unknown tuning_mode: {self.tuning_mode}")
        if self.head_type not in HEAD_TYPES:
            raise ValueError(f"unknown head_type: {self.head_type}")
        if self.train_sampling not in TRAIN_SAMPLING_MODES:
            raise ValueError(f"unknown train_sampling: {self.train_sampling}")
        if not isinstance(self.train_sampling_options, dict):
            raise ValueError("train_sampling_options must be a mapping")
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError(f"unknown precision: {self.precision}")
        if self.patch_size < 1:
            raise ValueError("patch_size must be positive")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")

    def to_dict(self):
        return asdict(self)


def load_config(path, **overrides):
    data = yaml.safe_load(Path(path).read_text()) or {}
    allowed = {item.name for item in fields(FinetuneConfig)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    values = {
        **data,
        **{key: value for key, value in overrides.items() if value is not None},
    }
    config = FinetuneConfig(**values)
    config.validate()
    return config
