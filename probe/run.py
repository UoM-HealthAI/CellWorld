import argparse

from probe.config import load_config
from probe.tasks import (
    run_annotation,
    run_niche_prediction,
    run_region_prediction,
)


TASKS = {
    "annotation": run_annotation,
    "region_prediction": run_region_prediction,
    "niche_prediction": run_niche_prediction,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_path")
    parser.add_argument("--dataset_name")
    parser.add_argument("--spatial_key")
    parser.add_argument("--output_dir")
    parser.add_argument("--embedding_cache_dir")
    parser.add_argument("--radius_idx", type=int, default=0)
    parser.add_argument("--all_radii", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ckpt")
    parser.add_argument("--patch_size", type=int)
    args = parser.parse_args()

    override_names = (
        "data_path",
        "dataset_name",
        "spatial_key",
        "output_dir",
        "embedding_cache_dir",
        "seed",
        "ckpt",
        "patch_size",
    )
    overrides = {
        name: getattr(args, name)
        for name in override_names
        if getattr(args, name) is not None
    }
    config = load_config(args.config, task=args.task, **overrides)
    TASKS[args.task](
        config,
        radius_idx=args.radius_idx,
        all_radii=args.all_radii,
    )


if __name__ == "__main__":
    main()
