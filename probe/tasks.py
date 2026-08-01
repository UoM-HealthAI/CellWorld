from pathlib import Path

import numpy as np
import torch

from probe.config import DATASET_CONFIG, PROJECT_ROOT
from probe.embed import embed_splits
from probe.fit import fit_probe, seed_probe
from probe.io import append_csv_row
from probe.metrics import accuracy, macro_f1, mae, mse, pcc
from probe.models import AnnotationProbe, NicheProbe
from probe.tools import center_grouped_mae, extract_niche_labels


def _output_dir(cfg, task_name):
    base = (
        Path(cfg.output_dir)
        if cfg.output_dir
        else PROJECT_ROOT / "output" / "probe"
    )
    path = base / task_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _run_categorical(cfg, label_key, task_name):
    label_column = DATASET_CONFIG[cfg.dataset_name].get(label_key)
    if not label_column:
        raise KeyError(
            f"dataset {cfg.dataset_name!r} does not define {label_key}"
        )
    train_features, val_features, train_adatas, val_adatas, d_model = (
        embed_splits(cfg)
    )
    train_values = np.concatenate(
        [np.asarray(adata.obs[label_column]).astype(str) for adata in train_adatas]
    )
    val_values = np.concatenate(
        [np.asarray(adata.obs[label_column]).astype(str) for adata in val_adatas]
    )
    classes = sorted(set(train_values) | set(val_values))
    class_ids = {value: index for index, value in enumerate(classes)}
    train_labels = torch.tensor(
        [class_ids[value] for value in train_values],
        dtype=torch.long,
        device=train_features.device,
    )
    val_labels = torch.tensor(
        [class_ids[value] for value in val_values],
        dtype=torch.long,
        device=val_features.device,
    )

    seed_probe(cfg.seed)
    model = AnnotationProbe(d_model, len(classes))

    def evaluate(current_model, features, labels):
        logits = current_model(features)
        return {
            "acc": accuracy(logits, labels),
            "f1": macro_f1(logits, labels, len(classes)),
        }, {}

    best, _ = fit_probe(
        model,
        train_features,
        train_labels,
        val_features,
        val_labels,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        seed=cfg.seed,
        evaluate=evaluate,
        monitor="f1",
        mode="max",
    )
    csv_path = _output_dir(cfg, task_name) / f"{cfg.dataset_name}.csv"
    append_csv_row(
        csv_path,
        ["dataset", "mode", "seed", "acc", "f1"],
        [
            cfg.dataset_name,
            "probe",
            cfg.seed,
            f"{best['acc']:.4f}",
            f"{best['f1']:.4f}",
        ],
    )


def run_annotation(cfg, **_):
    """Cell-type annotation with a frozen encoder and linear head."""
    _run_categorical(cfg, "label_col", "annotation")


def run_region_prediction(cfg, **_):
    """Region annotation with a frozen encoder and linear head."""
    _run_categorical(cfg, "region_col", "region_prediction")


def run_niche_prediction(cfg, radius_idx=0, all_radii=False):
    train_features, val_features, train_adatas, val_adatas, d_model = (
        embed_splits(cfg)
    )
    radii = DATASET_CONFIG[cfg.dataset_name]["niche_radii"]
    radius_indices = range(len(radii)) if all_radii else [radius_idx]
    output_dir = _output_dir(cfg, "niche_prediction")

    for index in radius_indices:
        radius = radii[index]
        train_targets, _ = extract_niche_labels(
            train_adatas, f"X_niche_{index}"
        )
        val_targets, center_types = extract_niche_labels(
            val_adatas, f"X_niche_{index}"
        )
        train_labels = torch.from_numpy(train_targets).to(train_features.device)
        val_labels = torch.from_numpy(val_targets).to(val_features.device)

        seed_probe(cfg.seed)
        model = NicheProbe(d_model, train_targets.shape[1])

        def evaluate(current_model, features, labels):
            predictions = current_model(features)
            return (
                {
                    "mse": mse(predictions, labels),
                    "mae": mae(predictions, labels),
                    "pcc": pcc(predictions, labels),
                },
                {"predictions": predictions.detach().cpu().numpy()},
            )

        best, extras = fit_probe(
            model,
            train_features,
            train_labels,
            val_features,
            val_labels,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            batch_size=cfg.batch_size,
            max_epochs=cfg.max_epochs,
            patience=cfg.patience,
            seed=cfg.seed,
            evaluate=evaluate,
            monitor="mse",
            mode="min",
        )
        base_row = [
            cfg.dataset_name,
            "probe",
            index,
            f"{radius:.4f}",
            cfg.seed,
        ]
        append_csv_row(
            output_dir / f"{cfg.dataset_name}.csv",
            [
                "dataset",
                "mode",
                "radius_idx",
                "radius",
                "seed",
                "mse",
                "mae",
                "pcc",
            ],
            base_row
            + [
                f"{best['mse']:.6f}",
                f"{best['mae']:.6f}",
                f"{best['pcc']:.4f}",
            ],
        )

        grouped = center_grouped_mae(
            extras["predictions"], val_targets, center_types
        )
        center_names = sorted(grouped)
        append_csv_row(
            output_dir / f"{cfg.dataset_name}_center_mae.csv",
            ["dataset", "mode", "radius_idx", "radius", "seed"]
            + center_names,
            base_row + [f"{grouped[name]:.6f}" for name in center_names],
        )
