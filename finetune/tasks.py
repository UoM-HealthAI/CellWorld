from dataclasses import asdict, dataclass

import numpy as np
import scanpy as sc
import torch
import torch.nn.functional as F

from finetune.metrics import accuracy, macro_f1, mae, mse, pcc


@dataclass(frozen=True)
class TaskState:
    name: str
    dataset_name: str
    output_names: tuple[str, ...]
    target_key: str
    target_source: str

    def to_dict(self):
        values = asdict(self)
        values["output_names"] = list(self.output_names)
        return values

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values["output_names"] = tuple(values["output_names"])
        return cls(**values)


class FinetuneTask:
    monitor = "f1"
    monitor_mode = "max"

    def __init__(self, state):
        self.state = state

    @property
    def output_dim(self):
        return len(self.state.output_names)

    def targets(self, adata, indices):
        raise NotImplementedError

    def loss(self, raw_outputs, targets):
        raise NotImplementedError

    def metrics(self, raw_outputs, targets):
        raise NotImplementedError

    def write_predictions(self, adata, raw_outputs):
        raise NotImplementedError


def _read_labels(paths, target_key):
    labels = set()
    for path in paths:
        adata = sc.read_h5ad(path, backed="r")
        if target_key not in adata.obs:
            adata.file.close()
            raise KeyError(f"{target_key!r} not found in adata.obs: {path}")
        labels.update(np.asarray(adata.obs[target_key]).astype(str))
        adata.file.close()
    return tuple(sorted(labels))


def _regression_spec(path, target_key):
    adata = sc.read_h5ad(path, backed="r")
    try:
        if target_key in adata.obs:
            values = np.asarray(adata.obs[target_key])
            try:
                values.astype(np.float32)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"regression target {target_key!r} in adata.obs must be "
                    "numeric"
                ) from error
            return "obs", (target_key,)
        if target_key in adata.obsm:
            values = adata.obsm[target_key]
            shape = values.shape
            output_dim = 1 if len(shape) == 1 else shape[1]
            names = list(getattr(values, "columns", []))
            if not names:
                names = list(
                    adata.uns.get(f"{target_key}_columns", [])
                )
            if len(names) != output_dim:
                names = [f"target_{index}" for index in range(output_dim)]
            return "obsm", tuple(str(name) for name in names)
        raise KeyError(
            f"{target_key!r} not found in adata.obs or adata.obsm: {path}"
        )
    finally:
        adata.file.close()


def _validate_regression_specs(paths, target_key):
    specs = [_regression_spec(path, target_key) for path in paths]
    source, output_names = specs[0]
    for current_source, current_names in specs[1:]:
        if current_source != source or current_names != output_names:
            raise ValueError(
                f"regression target {target_key!r} has inconsistent storage "
                "or output columns across training files"
            )
    return source, output_names


def _take_rows(matrix, indices):
    order = np.argsort(indices)
    rows = matrix[indices[order]]
    if hasattr(rows, "toarray"):
        rows = rows.toarray()
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return np.asarray(rows, dtype=np.float32)[inverse]


class ClassificationTask(FinetuneTask):
    @classmethod
    def from_dataset(cls, dataset_name, paths, target_key):
        return cls(
            TaskState(
                name="classification",
                dataset_name=dataset_name,
                output_names=_read_labels(paths, target_key),
                target_key=target_key,
                target_source="obs",
            )
        )

    def targets(self, adata, indices):
        labels = np.asarray(adata.obs[self.state.target_key]).astype(str)
        class_ids = {
            label: index for index, label in enumerate(self.state.output_names)
        }
        unknown = sorted(set(labels[indices]) - set(class_ids))
        if unknown:
            raise ValueError(f"data contains unseen classes: {unknown}")
        return torch.tensor(
            [class_ids[label] for label in labels[indices]],
            dtype=torch.long,
        )

    def loss(self, raw_outputs, targets):
        return F.cross_entropy(raw_outputs, targets)

    def metrics(self, raw_outputs, targets):
        return {
            "acc": accuracy(raw_outputs, targets),
            "f1": macro_f1(raw_outputs, targets, self.output_dim),
        }

    def write_predictions(self, adata, raw_outputs):
        probabilities = torch.softmax(raw_outputs, dim=-1).numpy()
        labels = np.asarray(self.state.output_names)[probabilities.argmax(-1)]
        adata.obs["cellworld_prediction"] = labels
        adata.obsm["cellworld_probabilities"] = probabilities
        adata.uns["cellworld_output_names"] = list(self.state.output_names)
        adata.uns["cellworld_target_key"] = self.state.target_key
        adata.uns["cellworld_task"] = self.state.name


class RegressionTask(FinetuneTask):
    monitor = "mse"
    monitor_mode = "min"

    @classmethod
    def from_dataset(cls, dataset_name, paths, target_key):
        target_source, output_names = _validate_regression_specs(
            paths, target_key
        )
        return cls(
            TaskState(
                name="regression",
                dataset_name=dataset_name,
                output_names=output_names,
                target_key=target_key,
                target_source=target_source,
            )
        )

    def targets(self, adata, indices):
        if self.state.target_source == "obs":
            values = np.asarray(
                adata.obs[self.state.target_key], dtype=np.float32
            )[indices, None]
        else:
            values = _take_rows(adata.obsm[self.state.target_key], indices)
            if values.ndim == 1:
                values = values[:, None]
        if not np.isfinite(values).all():
            raise ValueError(
                f"regression target {self.state.target_key!r} contains NaN "
                "or inf"
            )
        return torch.from_numpy(values)

    def loss(self, raw_outputs, targets):
        return F.mse_loss(raw_outputs, targets)

    def metrics(self, raw_outputs, targets):
        return {
            "mse": mse(raw_outputs, targets),
            "mae": mae(raw_outputs, targets),
            "pcc": pcc(raw_outputs, targets),
        }

    def write_predictions(self, adata, raw_outputs):
        predictions = raw_outputs.numpy()
        if self.output_dim == 1:
            adata.obs["cellworld_prediction"] = predictions[:, 0]
        else:
            adata.obsm["cellworld_prediction"] = predictions
        adata.uns["cellworld_output_names"] = list(self.state.output_names)
        adata.uns["cellworld_target_key"] = self.state.target_key
        adata.uns["cellworld_task"] = self.state.name


def build_task(name, dataset_name, train_paths, target_key):
    if name == "classification":
        return ClassificationTask.from_dataset(
            dataset_name, train_paths, target_key
        )
    if name == "regression":
        return RegressionTask.from_dataset(dataset_name, train_paths, target_key)
    raise ValueError(f"unknown task: {name}")


def task_from_state(state):
    if state.name == "classification":
        return ClassificationTask(state)
    if state.name == "regression":
        return RegressionTask(state)
    raise ValueError(f"unknown task: {state.name}")
