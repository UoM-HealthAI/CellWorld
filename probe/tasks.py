from pathlib import Path

import numpy as np
import torch

from probe.config import PROJECT_ROOT
from probe.data import embed_splits
from probe.io import append_csv_row
from probe.metrics import accuracy, macro_f1, mae, mse, pcc
from probe.model import AnnotationProbe, NicheProbe
from probe.trainer import fit_probe, seed_probe


def _output_dir(config, task_name):
    base = (
        Path(config.output_dir)
        if config.output_dir
        else PROJECT_ROOT / "output" / "probe"
    )
    path = base / task_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _categorical_values(adatas, target_key):
    return np.concatenate(
        [
            np.asarray(adata.obs[target_key]).astype(str)
            for adata in adatas
        ]
    )


def _run_categorical(config, task_name):
    train_features, val_features, train_adatas, val_adatas, embed_dim = (
        embed_splits(config)
    )
    train_values = _categorical_values(train_adatas, config.target_key)
    val_values = _categorical_values(val_adatas, config.target_key)
    classes = sorted(set(train_values))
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

    seed_probe(config.seed)
    model = AnnotationProbe(embed_dim, len(classes))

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
        lr=config.lr,
        weight_decay=config.weight_decay,
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        patience=config.patience,
        seed=config.seed,
        evaluate=evaluate,
        monitor="f1",
        mode="max",
    )
    append_csv_row(
        _output_dir(config, task_name) / f"{config.dataset_name}.csv",
        ["dataset", "target_key", "mode", "seed", "acc", "f1"],
        [
            config.dataset_name,
            config.target_key,
            "probe",
            config.seed,
            f"{best['acc']:.4f}",
            f"{best['f1']:.4f}",
        ],
    )


def run_annotation(config):
    """Cell-type annotation with a frozen encoder and linear head."""
    _run_categorical(config, "annotation")


def run_region_prediction(config):
    """Region prediction with a frozen encoder and linear head."""
    _run_categorical(config, "region_prediction")


def _niche_targets(adatas, target_key):
    targets = []
    for adata in adatas:
        counts = adata.obsm[target_key]
        if hasattr(counts, "toarray"):
            counts = counts.toarray()
        counts = np.asarray(counts, dtype=np.float32)
        row_sums = counts.sum(axis=1, keepdims=True)
        targets.append(counts / np.where(row_sums == 0, 1.0, row_sums))
    return np.concatenate(targets)


def run_niche_prediction(config):
    train_features, val_features, train_adatas, val_adatas, embed_dim = (
        embed_splits(config)
    )
    train_targets = _niche_targets(train_adatas, config.target_key)
    val_targets = _niche_targets(val_adatas, config.target_key)
    train_labels = torch.from_numpy(train_targets).to(train_features.device)
    val_labels = torch.from_numpy(val_targets).to(val_features.device)

    seed_probe(config.seed)
    model = NicheProbe(embed_dim, train_targets.shape[1])

    def evaluate(current_model, features, labels):
        predictions = current_model(features)
        return {
            "mse": mse(predictions, labels),
            "mae": mae(predictions, labels),
            "pcc": pcc(predictions, labels),
        }, {}

    best, _ = fit_probe(
        model,
        train_features,
        train_labels,
        val_features,
        val_labels,
        lr=config.lr,
        weight_decay=config.weight_decay,
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        patience=config.patience,
        seed=config.seed,
        evaluate=evaluate,
        monitor="mse",
        mode="min",
    )
    append_csv_row(
        _output_dir(config, "niche_prediction")
        / f"{config.dataset_name}.csv",
        ["dataset", "target_key", "mode", "seed", "mse", "mae", "pcc"],
        [
            config.dataset_name,
            config.target_key,
            "probe",
            config.seed,
            f"{best['mse']:.6f}",
            f"{best['mae']:.6f}",
            f"{best['pcc']:.4f}",
        ],
    )
