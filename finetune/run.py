import argparse

from finetune.config import (
    HEAD_TYPES,
    TASKS,
    TRAIN_SAMPLING_MODES,
    TUNING_MODES,
    load_config,
)
from finetune.trainer import is_main_process, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pretrained-ckpt")
    parser.add_argument("--data-path")
    parser.add_argument("--data-variant")
    parser.add_argument("--dataset-name")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--output-dir")
    parser.add_argument("--tuning-mode", choices=TUNING_MODES)
    parser.add_argument("--head-type", choices=HEAD_TYPES)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--encoder-lr", type=float)
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--gradient-accumulation-steps", type=int)
    parser.add_argument("--train-sampling", choices=TRAIN_SAMPLING_MODES)
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--radius-idx", type=int)
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=["fp32", "bf16"])
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    overrides = {
        name.replace("-", "_"): value
        for name, value in vars(args).items()
        if name != "config" and value is not None
    }
    best_path = train(load_config(args.config, **overrides))
    if is_main_process():
        print(f"best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
