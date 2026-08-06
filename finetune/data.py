from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scanpy as sc
import torch
from hilbertcurve.hilbertcurve import HilbertCurve
from torch.utils.data import Dataset

from data.dataset import pack_gene_inputs, select_topk_genes


def h5ad_paths(data_dir):
    paths = sorted(Path(data_dir).rglob("*.h5ad"))
    if not paths:
        raise FileNotFoundError(f"no h5ad files in {data_dir}")
    return paths


def resolve_dataset_root(data_path, dataset_name, data_variant):
    root = Path(data_path).expanduser()
    candidates = (
        root,
        root / data_variant / "downstream" / dataset_name,
        root / dataset_name,
    )
    for candidate in candidates:
        if (candidate / "train").is_dir() and (candidate / "val").is_dir():
            return candidate
    raise FileNotFoundError(
        f"could not resolve train/ and val/ below {root} for {dataset_name}"
    )


def normalize_coordinates(coordinates):
    coordinates = np.asarray(coordinates, dtype=np.float32).copy()
    coordinates -= coordinates.min(axis=0, keepdims=True)
    scale = coordinates.max()
    if scale > 0:
        coordinates /= scale
    return coordinates * 100


def hilbert_order(coordinates, grid_size=512):
    epsilon = 1e-6
    x = coordinates[:, 0].astype(np.float32)
    y = coordinates[:, 1].astype(np.float32)
    x_min, y_min = float(x.min()), float(y.min())
    x_scale = max(float(x.max()) - x_min, epsilon)
    y_scale = max(float(y.max()) - y_min, epsilon)
    quantized_x = np.clip(
        np.round((x - x_min) / x_scale * (grid_size - 1)),
        0,
        grid_size - 1,
    ).astype(np.uint32)
    quantized_y = np.clip(
        np.round((y - y_min) / y_scale * (grid_size - 1)),
        0,
        grid_size - 1,
    ).astype(np.uint32)
    curve = HilbertCurve(int(np.log2(grid_size)), 2)
    distances = np.asarray(
        [
            curve.distance_from_point([int(x_value), int(y_value)])
            for x_value, y_value in zip(quantized_x, quantized_y)
        ],
        dtype=np.uint64,
    )
    return np.argsort(distances, kind="mergesort")


@dataclass(frozen=True)
class H5ADSlide:
    path: Path
    gene_ids: np.ndarray
    coordinates: np.ndarray
    organ_id: int
    platform_id: int


def _load_slide(path, tokenizer, spatial_key):
    path = Path(path)
    adata = sc.read_h5ad(path, backed="r")
    coordinates = normalize_coordinates(adata.obsm[spatial_key])
    slide = H5ADSlide(
        path=path,
        gene_ids=np.asarray(
            [tokenizer.encode_gene(str(gene)) for gene in adata.var_names],
            dtype=np.int64,
        ),
        coordinates=coordinates,
        organ_id=tokenizer.encode_metadata(
            "organ", adata.uns.get("organ", "unknown")
        ),
        platform_id=tokenizer.encode_metadata(
            "platform", adata.uns.get("platform", "unknown")
        ),
    )
    adata.file.close()
    return slide


def _dense_rows(matrix, indices):
    order = np.argsort(indices)
    rows = matrix[indices[order]]
    if hasattr(rows, "toarray"):
        rows = rows.toarray()
    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))
    return np.asarray(rows, dtype=np.float32)[inverse_order]


def _build_patch_sample(
    slide,
    slide_index,
    cell_indices,
    task,
    max_len,
    with_targets,
):
    adata = sc.read_h5ad(slide.path, backed="r")
    expression = _dense_rows(adata.X, cell_indices)
    selected_indices, selected_values = select_topk_genes(
        expression,
        max_len,
    )
    gene_ids, values, gene_offsets = pack_gene_inputs(
        slide.gene_ids,
        selected_indices,
        selected_values,
    )
    sample = {
        "gene_ids": torch.from_numpy(gene_ids),
        "values": torch.from_numpy(values),
        "gene_offsets": torch.from_numpy(gene_offsets),
        "coordinates": torch.from_numpy(slide.coordinates[cell_indices]),
        "organ_id": torch.tensor(slide.organ_id, dtype=torch.long),
        "platform_id": torch.tensor(slide.platform_id, dtype=torch.long),
        "cell_indices": torch.from_numpy(
            cell_indices.astype(np.int64, copy=False)
        ),
        "slide_index": slide_index,
    }
    if with_targets:
        sample["targets"] = task.targets(adata, cell_indices)
    adata.file.close()
    return sample


class H5ADHilbertDataset(Dataset):
    """Deterministic, exhaustive Hilbert patches over one or more slides."""

    def __init__(
        self,
        paths,
        tokenizer,
        task,
        *,
        patch_size,
        max_len,
        spatial_key,
        with_targets,
    ):
        self.task = task
        self.patch_size = int(patch_size)
        self.max_len = int(max_len)
        self.with_targets = with_targets
        self.slides = [
            _load_slide(path, tokenizer, spatial_key) for path in paths
        ]
        self.patches = []
        for slide_index, slide in enumerate(self.slides):
            order = hilbert_order(slide.coordinates)
            for start in range(0, len(order), self.patch_size):
                self.patches.append(
                    (slide_index, order[start : start + self.patch_size])
                )

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        slide_index, cell_indices = self.patches[index]
        return _build_patch_sample(
            self.slides[slide_index],
            slide_index,
            cell_indices,
            self.task,
            self.max_len,
            with_targets=self.with_targets,
        )


def collate_finetune(samples):
    """Collate one Hilbert-ordered FOV chunk for encoder finetuning."""
    if len(samples) != 1:
        raise ValueError("finetune requires a local FOV batch size of 1")
    sample = samples[0]
    batch = {
        "model_batch": {
            "gene_ids": sample["gene_ids"],
            "values": sample["values"],
            "gene_offsets": sample["gene_offsets"],
            "coordinates": sample["coordinates"].unsqueeze(0),
            "organ_id": sample["organ_id"].unsqueeze(0),
            "platform_id": sample["platform_id"].unsqueeze(0),
        },
        "cell_indices": sample["cell_indices"].unsqueeze(0),
        "slide_index": torch.tensor([sample["slide_index"]]),
    }
    if "targets" in sample:
        batch["targets"] = sample["targets"].unsqueeze(0)
    return batch
