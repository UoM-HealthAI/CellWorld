# CellWorld

CellWorld is a joint-embedding predictive architecture for spatial
transcriptomics. Cells are represented as tokens, spatial regions are masked,
and the model predicts target-encoder representations of masked cells from
visible context and a small partial-expression hint.

This package contains the canonical pretraining implementation used in the
paper.

## Installation

CellWorld requires Python 3.10 or newer and PyTorch 2.5 or newer.

```bash
python -m pip install -e .
```

## Data format

Each slide is stored as a directory containing four files:

```text
data/mm/
├── train/
│   └── <platform>/<slide>/
│       ├── X.npy
│       ├── coords.npy
│       ├── gene_names.npy
│       └── meta.json
└── val/
    └── <platform>/<slide>/
        ├── X.npy
        ├── coords.npy
        ├── gene_names.npy
        └── meta.json
```

- `X.npy`: float array with shape `[num_cells, num_genes]`.
- `coords.npy`: float array with shape `[num_cells, 2]`.
- `gene_names.npy`: string array with shape `[num_genes]`.
- `meta.json`: JSON object containing `organ` and `platform`.

The default configurations search recursively under `data/mm/train` and
`data/mm/val`. Other locations can be supplied with OmegaConf CLI overrides.

## Training

Run pretraining on a single GPU:

```bash
GPUS=1 ./train.sh
```

Select another model size:

```bash
CONFIG=configs/large.yaml GPUS=1 ./train.sh
```

Run on multiple local GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 GPUS=4 ./train.sh
```

Override the data and output locations:

```bash
GPUS=1 ./train.sh \
  'data.slide_paths=[/path/to/mm/train]' \
  'data.val_slide_paths=[/path/to/mm/val]' \
  output.save_dir=/path/to/checkpoints
```

The resolved configuration is saved with every run. Checkpoints are written
under `<save_dir>/<group>/<timestamp>_<exp_name>/checkpoints`, and training
metrics are written to `logs/train.jsonl` inside the run directory.

Resume from a checkpoint:

```bash
GPUS=1 ./train.sh training.resume=/path/to/checkpoints/last.pt
```

## Frozen-encoder probes

Install the optional probe dependencies:

```bash
python -m pip install -e '.[probe]'
```

Probe data is read from `<data_path>/train/**/*.h5ad` and
`<data_path>/val/**/*.h5ad`. The available tasks are `annotation`,
`region_prediction`, and `niche_prediction`. Their default learning rates are
respectively `1e-1`, `1e-2`, and `1e-3`.

```bash
python -m probe \
  --task annotation \
  --config probe/configs/cellworld.yaml \
  --ckpt /path/to/checkpoint.pt \
  --data_path /path/to/downstream/dataset \
  --dataset_name cosmx_liver_normal
```

For `niche_prediction`, pass `--radius_idx N` or `--all_radii`.
Dataset-specific label columns and niche radii are defined in
`probe/config.py`.

## Finetuning and inference

Install the optional dependencies and finetune the encoder plus a supervised
head:

```bash
python -m pip install -e '.[finetune]'
python -m finetune \
  --config finetune/configs/cellworld.yaml \
  --pretrained-ckpt /path/to/pretrained/checkpoint.pt \
  --data-path /path/to/downstream/data \
  --dataset-name cosmx_liver_normal \
  --task annotation
```

The available tasks are `annotation`, `region_prediction`, and
`niche_prediction`. Tuning modes are `head_only` and `full`. The default
paper protocol finetunes the full encoder with a linear head. Training uses
complete FOVs when they fit within `patch_size`, and deterministic,
non-overlapping Hilbert chunks for larger FOVs. Validation is always
deterministic and exhaustive.

The earlier overlapping KNN sampler is also available without changing the
training loop. Select it in the finetuning config when an experiment needs
epoch-resampled local neighborhoods:

```yaml
train_sampling: knn
train_sampling_options:
  oversample: 2
  target_cells_per_subslide: 50000
```

Hilbert remains the default paper path. KNN uses farthest-point seeds and
keeps validation and inference on exhaustive Hilbert chunks.

Multi-GPU finetuning is launched with `torchrun`:

```bash
torchrun --standalone --nproc_per_node=4 -m finetune \
  --config finetune/configs/cellworld.yaml \
  --pretrained-ckpt /path/to/pretrained/checkpoint.pt \
  --data-path /path/to/downstream/data \
  --dataset-name cosmx_liver_normal \
  --task annotation \
  --gradient-accumulation-steps 2
```

DDP loss scaling weights every cell equally across ranks and accumulation
steps, even when FOVs contain different numbers of cells. The local FOV batch
size is 1. The example above therefore has
a global FOV batch size of `4 GPUs × 2 accumulation steps = 8`.

Finetuned checkpoints are self-contained and can be used on a single h5ad:

```bash
python -m finetune.infer \
  --ckpt output/finetune/annotation/cosmx_liver_normal/seed42/best.pt \
  --input /path/to/slide.h5ad \
  --output /path/to/slide.predicted.h5ad
```

## Model configurations

All configurations use 2D ALiBi, random cell masking, a 60% mask ratio, a 10%
partial-expression hint, MSE prediction loss, and an EMA target encoder.

| Config | Encoder | Heads | Predictor | Batch/GPU | Steps |
|---|---:|---:|---:|---:|---:|
| `small.yaml` | 192 × 6 | 6 | 96 × 3 | 32 | 10,000 |
| `base.yaml` | 384 × 8 | 6 | 192 × 3 | 32 | 10,000 |
| `large.yaml` | 512 × 12 | 8 | 256 × 3 | 16 | 10,000 |
| `huge.yaml` | 768 × 16 | 12 | 384 × 3 | 8 | 10,000 |

## Source layout

```text
configs/       Structured configuration and model-size recipes
data/          Memmap dataset, patch sampling, and vocabularies
masking/       Random cell masking
model/         Cell tokenizer, spatial encoder, predictor, and JEPA model
probe/         Frozen annotation, region-prediction, and niche-prediction probes
finetune/      Supervised adaptation and h5ad inference
engines.py     DDP training, validation, checkpointing, and resume
train.py       Python entry point
train.sh       Local torchrun launcher
```

## Development

Install the development dependencies and run the test suite:

```bash
python -m pip install -e '.[dev]'
pytest
```

See `CONTRIBUTING.md` for contribution guidelines and `CITATION.cff` for the
machine-readable software citation.

## License

CellWorld is released under the MIT License. See `LICENSE` for details.
