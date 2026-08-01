from dataclasses import dataclass, fields
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_CONFIG = {
    "cosmx_liver_cancer": {
        "label_col": "cellType",
        "region_col": "niche",
        "niche_radii": [0.21, 0.30, 0.49, 0.71],
    },
    "cosmx_liver_normal": {
        "label_col": "cellType",
        "region_col": "niche",
        "niche_radii": [0.25, 0.35, 0.56, 0.81],
    },
    "adult_umb5958": {
        "label_col": "H1_annotation",
        "region_col": None,
        "niche_radii": [0.29, 0.42, 0.68, 0.99],
    },
    "pulmonary_fibrosis_xenium": {
        "label_col": "final_CT",
        "region_col": "CNiche",
        "niche_radii": [0.12, 0.17, 0.28, 0.40],
    },
}

TASK_DEFAULTS = {
    "annotation": {
        "lr": 1e-1,
        "batch_size": 64,
        "weight_decay": 1e-7,
        "patience": 5,
        "max_epochs": 50,
    },
    "region_prediction": {
        "lr": 1e-2,
        "batch_size": 64,
        "weight_decay": 1e-7,
        "patience": 5,
        "max_epochs": 50,
    },
    "niche_prediction": {
        "lr": 1e-3,
        "batch_size": 64,
        "weight_decay": 1e-6,
        "patience": 5,
        "max_epochs": 50,
    },
}


@dataclass
class ProbeConfig:
    ckpt: str = ""
    data_path: str = ""
    dataset_name: str = ""
    spatial_key: str = "spatial"
    output_dir: str = ""
    embedding_cache_dir: str = ""
    patch_size: int = 4096
    device: str = "cuda"
    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 50
    patience: int = 10
    seed: int = 42


def load_config(yaml_path: str, task: str, **overrides) -> ProbeConfig:
    with open(yaml_path) as config_file:
        data = yaml.safe_load(config_file) or {}
    override_values = {
        key: value for key, value in overrides.items() if value is not None
    }
    merged = {**TASK_DEFAULTS[task], **data, **override_values}
    allowed = {item.name for item in fields(ProbeConfig)}
    return ProbeConfig(**{key: value for key, value in merged.items() if key in allowed})
