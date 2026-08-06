from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from probe.config import PROJECT_ROOT
from probe.data import embed_splits
from probe.io import append_csv_row
from probe.metrics import accuracy, macro_f1, mae, mse, pcc
from probe.model import LinearProbe
from probe.trainer import fit_probe, seed_probe


def _output_dir(config):
    base = (
        Path(config.output_dir)
        if config.output_dir
        else PROJECT_ROOT / "output" / "probe"
    )
    path = base / config.task
    path.mkdir(parents=True, exist_ok=True)
    return path


def _classification_values(adatas, target_key):
    values = []
    for adata in adatas:
        if target_key not in adata.obs:
            raise KeyError(f"{target_key!r} not found in adata.obs")
        values.append(np.asarray(adata.obs[target_key]).astype(str))
    return np.concatenate(values)


def _regression_array(adata, target_key):
    if target_key in adata.obs:
        values = np.asarray(adata.obs[target_key], dtype=np.float32)[:, None]
    elif target_key in adata.obsm:
        values = adata.obsm[target_key]
        if hasattr(values, "toarray"):
            values = values.toarray()
        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = values[:, None]
    else:
        raise KeyError(
            f"{target_key!r} not found in adata.obs or adata.obsm"
        )
    if values.ndim != 2:
        raise ValueError(
            f"regression target {target_key!r} must be one- or two-dimensional"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"regression target {target_key!r} contains NaN or inf")
    return values


def _regression_values(adatas, target_key):
    arrays = [_regression_array(adata, target_key) for adata in adatas]
    widths = {array.shape[1] for array in arrays}
    if len(widths) != 1:
        raise ValueError(
            f"regression target {target_key!r} has inconsistent dimensions"
        )
    return np.concatenate(arrays)


def _fit(config, model, train_features, train_targets, val_features,
         val_targets, *, loss_fn, evaluate, monitor, mode):
    seed_probe(config.seed)
    return fit_probe(
        model,
        train_features,
        train_targets,
        val_features,
        val_targets,
        lr=config.lr,
        weight_decay=config.weight_decay,
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        patience=config.patience,
        seed=config.seed,
        evaluate=evaluate,
        loss_fn=loss_fn,
        monitor=monitor,
        mode=mode,
    )


def run_classification(config):
    """Fit a linear classifier on frozen CellWorld representations."""
    train_features, val_features, train_adatas, val_adatas, embed_dim = (
        embed_splits(config)
    )
    train_values = _classification_values(train_adatas, config.target_key)
    val_values = _classification_values(val_adatas, config.target_key)
    classes = tuple(sorted(set(train_values)))
    class_ids = {value: index for index, value in enumerate(classes)}
    unknown = sorted(set(val_values) - set(classes))
    if unknown:
        raise ValueError(f"validation contains unseen classes: {unknown}")
    train_targets = torch.tensor(
        [class_ids[value] for value in train_values],
        dtype=torch.long,
        device=train_features.device,
    )
    val_targets = torch.tensor(
        [class_ids[value] for value in val_values],
        dtype=torch.long,
        device=val_features.device,
    )
    model = LinearProbe(embed_dim, len(classes))

    def evaluate(current_model, features, targets):
        logits = current_model(features)
        return {
            "acc": accuracy(logits, targets),
            "f1": macro_f1(logits, targets, len(classes)),
        }, {}

    best, _ = _fit(
        config,
        model,
        train_features,
        train_targets,
        val_features,
        val_targets,
        loss_fn=F.cross_entropy,
        evaluate=evaluate,
        monitor="f1",
        mode="max",
    )
    append_csv_row(
        _output_dir(config) / f"{config.dataset_name}.csv",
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


def run_regression(config):
    """Fit a linear regressor on frozen CellWorld representations."""
    train_features, val_features, train_adatas, val_adatas, embed_dim = (
        embed_splits(config)
    )
    train_values = _regression_values(train_adatas, config.target_key)
    val_values = _regression_values(val_adatas, config.target_key)
    if train_values.shape[1] != val_values.shape[1]:
        raise ValueError(
            f"regression target {config.target_key!r} has inconsistent "
            "train/validation dimensions"
        )
    train_targets = torch.from_numpy(train_values).to(train_features.device)
    val_targets = torch.from_numpy(val_values).to(val_features.device)
    model = LinearProbe(embed_dim, train_values.shape[1])

    def evaluate(current_model, features, targets):
        predictions = current_model(features)
        return {
            "mse": mse(predictions, targets),
            "mae": mae(predictions, targets),
            "pcc": pcc(predictions, targets),
        }, {}

    best, _ = _fit(
        config,
        model,
        train_features,
        train_targets,
        val_features,
        val_targets,
        loss_fn=F.mse_loss,
        evaluate=evaluate,
        monitor="mse",
        mode="min",
    )
    append_csv_row(
        _output_dir(config) / f"{config.dataset_name}.csv",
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
