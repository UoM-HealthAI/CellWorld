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

## Pretrained checkpoints

The canonical small, base, large, and huge pretrained checkpoints are hosted
in the private Hugging Face repository
[Haiping-UoM/CellWorld](https://huggingface.co/Haiping-UoM/CellWorld).
Access requires authorization and Hugging Face authentication.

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

Data locations are runtime inputs and are intentionally omitted from the
model configurations. Supply them with OmegaConf CLI overrides.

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
`region_prediction`, and `niche_prediction`.

```bash
python -m probe \
  --config probe/configs/cellworld.yaml \
  --pretrained-ckpt /path/to/pretrained/checkpoint.pt \
  --data-path /path/to/downstream/data \
  --dataset-name my_dataset \
  --task annotation \
  --target-key cell_type
```

Probe and finetune share the same `task`, `target_key`, data-path, dataset,
spatial-key, and patch-size interface. Probe caches frozen embeddings and
trains only a linear head; finetune updates the encoder and its supervised
head.

## Finetuning and inference

Install the optional dependencies and finetune the encoder plus a supervised
head:

```bash
python -m pip install -e '.[finetune]'
python -m finetune \
  --config finetune/configs/cellworld.yaml \
  --pretrained-ckpt /path/to/pretrained/checkpoint.pt \
  --data-path /path/to/downstream/data \
  --dataset-name my_dataset \
  --task annotation \
  --target-key cell_type
```

The available tasks are `annotation`, `region_prediction`, and
`niche_prediction`. Finetuning always updates the full encoder and supervised
head; frozen-encoder evaluation belongs in `probe/`. The default head is
linear. Training uses complete FOVs when they fit within `patch_size`, and
deterministic, non-overlapping Hilbert chunks for larger FOVs. Validation is
always deterministic and exhaustive.

`target_key` names the supervised target supplied by the user. Annotation and
region prediction read it from `adata.obs`; niche prediction reads a
precomputed composition matrix from `adata.obsm`. Niche radius selection and
target construction happen upstream and are not finetuning hyperparameters.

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
  --dataset-name my_dataset \
  --task annotation \
  --target-key cell_type \
  --gradient-accumulation-steps 2
```

DDP loss scaling weights every cell equally across ranks and accumulation
steps, even when FOVs contain different numbers of cells. The local FOV batch
size is 1. The example above therefore has
a global FOV batch size of `4 GPUs × 2 accumulation steps = 8`.

Finetuned checkpoints are self-contained and can be used on a single h5ad:

```bash
python -m finetune.infer \
  --ckpt output/finetune/annotation/my_dataset/seed42/best.pt \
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

## License

CellWorld is released under the MIT License. See `LICENSE` for details.
