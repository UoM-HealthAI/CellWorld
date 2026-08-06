# Contributing to CellWorld

Thank you for contributing to CellWorld.

## Development setup

Use Python 3.10 or newer and install the project with its development
dependencies:

```bash
python -m pip install -e '.[dev]'
```

Optional probe and finetuning dependencies can be installed with:

```bash
python -m pip install -e '.[probe,finetune,dev]'
```

## Before submitting a change

Run the tests from the repository root:

```bash
pytest
python train.py --validate-config configs/small.yaml > /dev/null
```

Keep changes focused, document user-visible behavior, and add or update tests
when behavior changes. Do not commit datasets, checkpoints, generated outputs,
credentials, or machine-specific paths.

## Issues and pull requests

Use GitHub issues for reproducible bug reports and feature proposals. Include
the CellWorld version, Python and PyTorch versions, the command you ran, and a
minimal error trace. Pull requests should explain the motivation, summarize
the implementation, and describe how the change was tested.
