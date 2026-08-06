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
    def from_dataset(cls, name, dataset_name, paths, target_key):
        return cls(
            TaskState(
                name=name,
                dataset_name=dataset_name,
                output_names=_read_labels(paths, target_key),
                target_key=target_key,
            )
        )

    def targets(self, adata, indices):
        labels = np.asarray(adata.obs[self.state.target_key]).astype(str)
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
    def from_dataset(cls, dataset_name, path, target_key):
        adata = sc.read_h5ad(path, backed="r")
        targets = adata.obsm[target_key]
        output_dim = targets.shape[1]
        names = list(getattr(targets, "columns", []))
        if not names:
            names = list(adata.uns.get("niche_info", {}).get("columns", []))
        adata.file.close()
        if not names:
            names = [f"cell_type_{index}" for index in range(output_dim)]
        return cls(
            TaskState(
                name="niche_prediction",
                dataset_name=dataset_name,
                output_names=tuple(names),
                target_key=target_key,
            )
        )

    def targets(self, adata, indices):
        counts = adata.obsm[self.state.target_key][indices]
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
        adata.uns["cellworld_niche_prediction_target_key"] = (
            self.state.target_key
        )


def build_task(name, dataset_name, train_paths, target_key):
    if name == "annotation":
        return CategoricalTask.from_dataset(
            name, dataset_name, train_paths, target_key
        )
    if name == "region_prediction":
        return CategoricalTask.from_dataset(
            name, dataset_name, train_paths, target_key
        )
    if name == "niche_prediction":
        return NichePredictionTask.from_dataset(
            dataset_name, train_paths[0], target_key
        )
    raise ValueError(f"unknown task: {name}")


def task_from_state(state):
    if state.name in {"annotation", "region_prediction"}:
        return CategoricalTask(state)
    if state.name == "niche_prediction":
        return NichePredictionTask(state)
    raise ValueError(f"unknown task: {state.name}")
