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

## Linear probing

Install the optional probe dependencies:

```bash
python -m pip install -e '.[probe]'
```

Linear-probe data is read from `<data_path>/train/**/*.h5ad` and
`<data_path>/val/**/*.h5ad`. The encoder is frozen and only a linear head is
trained. The interface supports two general problem types:

| Task | Target | Example applications |
|---|---|---|
| `classification` | categorical `adata.obs[target_key]` | cell-type annotation; tissue-region prediction |
| `regression` | numeric `adata.obs[target_key]` or `adata.obsm[target_key]` | scalar regression; precomputed niche-composition prediction |

Application-specific target construction is intentionally kept outside the
core API. For example, a preprocessing script can compute a row-normalized
neighborhood-composition matrix and store it in `adata.obsm` for vector
regression; CellWorld consumes the supplied numerical target without applying
task-specific normalization. Optional vector-output names can be stored in
`adata.uns[f"{target_key}_columns"]`.

```bash
python -m probe \
  --config probe/configs/cellworld.yaml \
  --pretrained-ckpt /path/to/pretrained/checkpoint.pt \
  --data-path /path/to/downstream/data \
  --dataset-name my_dataset \
  --task classification \
  --target-key cell_type
```

Linear probing and fine-tuning share the same `task`, `target_key`, data-path,
dataset, spatial-key, and patch-size interface. Linear probing caches frozen
embeddings and writes metrics without saving a model checkpoint.

## Fine-tuning

Install the optional dependencies and fine-tune the encoder plus a supervised
head:

```bash
python -m pip install -e '.[finetune]'
python -m finetune \
  --config finetune/configs/cellworld.yaml \
  --pretrained-ckpt /path/to/pretrained/checkpoint.pt \
  --data-path /path/to/downstream/data \
  --dataset-name my_dataset \
  --task classification \
  --target-key cell_type
```

Fine-tuning uses the same `classification` and `regression` tasks described
above, but updates the full encoder together with its supervised head. The
default head is linear. Training uses complete FOVs when they fit within
`patch_size`, and deterministic, non-overlapping Hilbert chunks for larger
FOVs. Validation is always deterministic and exhaustive.

The earlier overlapping KNN sampler is also available without changing the
training loop. Select it in the fine-tuning config when an experiment needs
epoch-resampled local neighborhoods:

```yaml
train_sampling: knn
train_sampling_options:
  oversample: 2
  target_cells_per_subslide: 50000
```

Hilbert remains the default paper path. KNN uses farthest-point seeds and
keeps validation and inference on exhaustive Hilbert chunks.

Multi-GPU fine-tuning is launched with `torchrun`:

```bash
torchrun --standalone --nproc_per_node=4 -m finetune \
  --config finetune/configs/cellworld.yaml \
  --pretrained-ckpt /path/to/pretrained/checkpoint.pt \
  --data-path /path/to/downstream/data \
  --dataset-name my_dataset \
  --task classification \
  --target-key cell_type \
  --gradient-accumulation-steps 2
```

DDP loss scaling weights every cell equally across ranks and accumulation
steps, even when FOVs contain different numbers of cells. The local FOV batch
size is 1. The example above therefore has
a global FOV batch size of `4 GPUs × 2 accumulation steps = 8`.

## Inference

Fine-tuned checkpoints are self-contained and can be applied to a single
`.h5ad` file:

```bash
python -m finetune.infer \
  --ckpt output/finetune/classification/my_dataset/seed42/best.pt \
  --input /path/to/slide.h5ad \
  --output /path/to/slide.predicted.h5ad
```

Classification writes predicted labels to
`adata.obs["cellworld_prediction"]` and class probabilities to
`adata.obsm["cellworld_probabilities"]`. Scalar regression writes predictions
to `adata.obs["cellworld_prediction"]`; vector regression writes them to
`adata.obsm["cellworld_prediction"]`.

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
probe/         Frozen-encoder linear probes for classification and regression
finetune/      Supervised adaptation and h5ad inference
engines.py     DDP training, validation, checkpointing, and resume
train.py       Python entry point
train.sh       Local torchrun launcher
```

## License

CellWorld is released under the MIT License. See `LICENSE` for details.
