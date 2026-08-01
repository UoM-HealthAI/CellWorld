from dataclasses import dataclass, field
from typing import Optional
from omegaconf import OmegaConf, MISSING


@dataclass
class DataConfig:
    slide_paths: list[str] = field(default_factory=list)
    val_slide_paths: list[str] = field(default_factory=list)
    patch_size: int = 4096
    oversample: int = 4
    val_oversample: int = 1
    target_cells_per_subslide: int = 50000
    target_partial_keep_ratio: float = 0.10


@dataclass
class VocabConfig:
    gene_vocab_size: Optional[int] = None
    organ_vocab_size: Optional[int] = None
    platform_vocab_size: Optional[int] = None
    gene_pad_id: int = 0


@dataclass
class GeneEncoderConfig:
    max_len: int = 300


@dataclass
class SpatialEncodingConfig:
    normalize: str = "center_scale"
    alibi_scale: float = 1.0


@dataclass
class ModelConfig:
    embed_dim: int = 192
    encoder_depth: int = 6
    encoder_heads: int = 6
    predictor_depth: int = 3
    predictor_heads: int = 3
    predictor_dim: int = 96
    mlp_ratio: float = 2.0
    dropout: float = 0.1
    gene_encoder: GeneEncoderConfig = field(default_factory=GeneEncoderConfig)
    spatial_encoding: SpatialEncodingConfig = field(default_factory=SpatialEncodingConfig)


@dataclass
class MaskingConfig:
    mask_ratio: float = 0.6


@dataclass
class TrainingConfig:
    epochs: int = 100
    total_steps: int = 0          # >0 → step-based mode; supersedes epochs
    batch_size: int = 1
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 10
    warmup_steps: int = 0         # used only when total_steps > 0
    ema_start: float = 0.996
    ema_end: float = 1.0
    num_workers: int = 4
    grad_clip: float = 1.0
    seed: int = 0
    resume: Optional[str] = None
    precision: str = "bf16"  # "fp32" or "bf16"
    gradient_accumulation_steps: int = 1


@dataclass
class LoggingConfig:
    group: str = "benchmark_v0"


@dataclass
class OutputConfig:
    save_dir: str = MISSING
    save_every: int = 10
    val_every: int = 1


@dataclass
class Config:
    exp_name: Optional[str] = "cellworld"
    data: DataConfig = field(default_factory=DataConfig)
    vocab: VocabConfig = field(default_factory=VocabConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


# Register for structured config
OmegaConf.register_new_resolver("len", len, replace=True)
