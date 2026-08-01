from dataclasses import asdict, dataclass

import numpy as np
import scanpy as sc
import torch
import torch.nn.functional as F

from finetune.metrics import accuracy, macro_f1, mae, mse, pcc
from probe.config import DATASET_CONFIG


@dataclass(frozen=True)
class TaskState:
    name: str
    dataset_name: str
    output_names: tuple[str, ...]
    label_col: str | None = None
    niche_key: str | None = None
    radius: float | None = None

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

    def predictions(self, raw_outputs):
        return raw_outputs

    def loss(self, raw_outputs, targets):
        raise NotImplementedError

    def metrics(self, raw_outputs, targets):
        raise NotImplementedError

    def write_predictions(self, adata, raw_outputs):
        raise NotImplementedError


def _read_labels(paths, column):
    labels = set()
    for path in paths:
        adata = sc.read_h5ad(path, backed="r")
        labels.update(np.asarray(adata.obs[column]).astype(str))
        adata.file.close()
    return tuple(sorted(labels))


class CategoricalTask(FinetuneTask):
    @classmethod
    def from_dataset(cls, name, dataset_name, paths, label_col):
        return cls(
            TaskState(
                name=name,
                dataset_name=dataset_name,
                output_names=_read_labels(paths, label_col),
                label_col=label_col,
            )
        )

    def targets(self, adata, indices):
        labels = np.asarray(adata.obs[self.state.label_col]).astype(str)
        class_ids = {
            label: index for index, label in enumerate(self.state.output_names)
        }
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
        if self.state.name == "annotation":
            adata.obs["cellworld_annotation"] = labels
            adata.obsm["cellworld_annotation_prob"] = probabilities
            adata.uns["cellworld_annotation_classes"] = list(
                self.state.output_names
            )
        else:
            adata.obs["cellworld_region_prediction"] = labels
            adata.obsm["cellworld_region_prediction_prob"] = probabilities
            adata.uns["cellworld_region_prediction_classes"] = list(
                self.state.output_names
            )


class NichePredictionTask(FinetuneTask):
    monitor = "mse"
    monitor_mode = "min"

    @classmethod
    def from_dataset(cls, dataset_name, path, radius_idx, radius):
        adata = sc.read_h5ad(path, backed="r")
        niche_key = f"X_niche_{radius_idx}"
        output_dim = adata.obsm[niche_key].shape[1]
        names = list(adata.uns.get("niche_info", {}).get("columns", []))
        adata.file.close()
        if not names:
            names = [f"cell_type_{index}" for index in range(output_dim)]
        return cls(
            TaskState(
                name="niche_prediction",
                dataset_name=dataset_name,
                output_names=tuple(names),
                niche_key=niche_key,
                radius=radius,
            )
        )

    def targets(self, adata, indices):
        counts = adata.obsm[self.state.niche_key][indices]
        if hasattr(counts, "toarray"):
            counts = counts.toarray()
        counts = np.asarray(counts, dtype=np.float32)
        row_sums = counts.sum(1, keepdims=True)
        return torch.from_numpy(counts / np.where(row_sums == 0, 1.0, row_sums))

    def predictions(self, raw_outputs):
        positive = F.softplus(raw_outputs) + 1e-8
        return positive / positive.sum(-1, keepdim=True)

    def loss(self, raw_outputs, targets):
        return F.mse_loss(self.predictions(raw_outputs), targets)

    def metrics(self, raw_outputs, targets):
        predictions = self.predictions(raw_outputs)
        return {
            "mse": mse(predictions, targets),
            "mae": mae(predictions, targets),
            "pcc": pcc(predictions, targets),
        }

    def write_predictions(self, adata, raw_outputs):
        adata.obsm["cellworld_niche_prediction"] = self.predictions(
            raw_outputs
        ).numpy()
        adata.uns["cellworld_niche_prediction_cell_types"] = list(
            self.state.output_names
        )
        adata.uns["cellworld_niche_prediction_radius"] = self.state.radius


def build_task(name, dataset_name, train_paths, radius_idx):
    dataset = DATASET_CONFIG[dataset_name]
    if name == "annotation":
        return CategoricalTask.from_dataset(
            name, dataset_name, train_paths, dataset["label_col"]
        )
    if name == "region_prediction":
        if dataset["region_col"] is None:
            raise ValueError(f"dataset {dataset_name} has no region labels")
        return CategoricalTask.from_dataset(
            name, dataset_name, train_paths, dataset["region_col"]
        )
    if name == "niche_prediction":
        radii = dataset["niche_radii"]
        return NichePredictionTask.from_dataset(
            dataset_name, train_paths[0], radius_idx, radii[radius_idx]
        )
    raise ValueError(f"unknown task: {name}")


def task_from_state(state):
    if state.name in {"annotation", "region_prediction"}:
        return CategoricalTask(state)
    if state.name == "niche_prediction":
        return NichePredictionTask(state)
    raise ValueError(f"unknown task: {state.name}")
