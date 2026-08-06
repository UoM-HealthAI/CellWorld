import argparse

from probe.config import TASKS, load_config
from probe.tasks import run_classification, run_regression


TASK_RUNNERS = {
    "classification": run_classification,
    "regression": run_regression,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pretrained-ckpt")
    parser.add_argument("--data-path")
    parser.add_argument("--data-variant")
    parser.add_argument("--dataset-name")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--target-key")
    parser.add_argument("--output-dir")
    parser.add_argument("--spatial-key")
    parser.add_argument("--embedding-cache-dir")
    parser.add_argument("--patch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    overrides = {
        name.replace("-", "_"): value
        for name, value in vars(args).items()
        if name != "config" and value is not None
    }
    config = load_config(args.config, **overrides)
    TASK_RUNNERS[config.task](config)


if __name__ == "__main__":
    main()
