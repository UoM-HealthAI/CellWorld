from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TASKS = {"annotation", "region_prediction", "niche_prediction"}


@dataclass
class ProbeConfig:
    pretrained_ckpt: str = ""
    data_path: str = ""
    data_variant: str = "hvg"
    dataset_name: str = ""
    task: str = "annotation"
    target_key: str = ""
    output_dir: str = "output/probe"

    spatial_key: str = "spatial"
    embedding_cache_dir: str = "output/probe_cache"
    patch_size: int = 4096

    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 50
    patience: int = 10

    device: str = "cuda"
    seed: int = 42

    def validate(self):
        for name in (
            "pretrained_ckpt",
            "data_path",
            "dataset_name",
            "target_key",
        ):
            if not getattr(self, name):
                raise ValueError(f"{name} is required")
        if self.task not in TASKS:
            raise ValueError(f"unknown task: {self.task}")
        if self.patch_size < 1:
            raise ValueError("patch_size must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

    def to_dict(self):
        return asdict(self)


def load_config(path, **overrides):
    data = yaml.safe_load(Path(path).read_text()) or {}
    allowed = {item.name for item in fields(ProbeConfig)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    values = {
        **data,
        **{key: value for key, value in overrides.items() if value is not None},
    }
    config = ProbeConfig(**values)
    config.validate()
    return config
