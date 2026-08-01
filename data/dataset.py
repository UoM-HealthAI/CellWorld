import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import Dataset

from data.tokenizer import Tokenizer


def _normalize_coords(coords: np.ndarray) -> np.ndarray:
    coords = coords.astype(np.float32).copy()
    coords -= coords.min(axis=0, keepdims=True)
    scale = coords.max()
    if scale > 0:
        coords /= scale
    return coords * 100


def select_topk_genes(
    values: np.ndarray,
    max_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select up to ``max_len`` highest-valued genes in arbitrary order."""
    num_selected = min(max_len, values.shape[1])
    indices = np.argpartition(
        -values,
        kth=num_selected - 1,
        axis=1,
    )[:, :num_selected]
    selected_values = np.take_along_axis(
        values, indices, axis=1
    ).astype(np.float32)
    return indices, selected_values


def fps(coords: np.ndarray, n_seeds: int, rng: np.random.Generator) -> np.ndarray:
    n = len(coords)
    seeds = np.empty(n_seeds, dtype=np.int64)
    seeds[0] = rng.integers(n)
    d = ((coords - coords[seeds[0]]) ** 2).sum(-1)
    for i in range(1, n_seeds):
        seeds[i] = d.argmax()
        d = np.minimum(d, ((coords - coords[seeds[i]]) ** 2).sum(-1))
    return seeds


def _pack_selected_genes(
    canonical_gene_ids: np.ndarray,
    selected_local_indices: np.ndarray,
    selected_values: np.ndarray,
    keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack selected genes row-by-row for ``EmbeddingBag``."""
    counts = keep.sum(axis=1, dtype=np.int64)
    offsets = np.zeros(len(counts), dtype=np.int64)
    np.cumsum(counts[:-1], out=offsets[1:])

    packed_local_indices = selected_local_indices[keep]
    gene_ids = canonical_gene_ids[packed_local_indices].astype(
        np.int64,
        copy=False,
    )
    values = selected_values[keep].astype(np.float32, copy=False)
    return gene_ids, values, offsets


def pack_gene_inputs(
    canonical_gene_ids: np.ndarray,
    selected_local_indices: np.ndarray,
    selected_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack the valid genes from a per-cell top-k selection."""
    return _pack_selected_genes(
        canonical_gene_ids,
        selected_local_indices,
        selected_values,
        selected_values > 0,
    )


def _sample_packed_partial_hint(
    canonical_gene_ids: np.ndarray,
    selected_local_indices: np.ndarray,
    selected_values: np.ndarray,
    keep_ratio: float,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample valid target genes and return packed partial-hint bags."""
    if not 0.0 <= keep_ratio <= 1.0:
        raise ValueError(f"keep_ratio must be in [0, 1], got {keep_ratio}")

    valid = selected_values > 0
    num_valid = int(valid.sum())
    random = (
        np.random.random(num_valid)
        if rng is None
        else rng.random(num_valid)
    )

    keep = np.zeros_like(valid)
    keep[valid] = random < keep_ratio
    return _pack_selected_genes(
        canonical_gene_ids,
        selected_local_indices,
        selected_values,
        keep,
    )


class SlideContainer:
    def __init__(
        self,
        slide_dir: str,
        tokenizer: Tokenizer,
        target_cells_per_subslide: int = 50000,
        build_subslides: bool = True,
    ):
        p = Path(slide_dir)
        self.path = str(p)
        self.X_mm = np.load(p / "X.npy", mmap_mode="r")
        self.coords = _normalize_coords(np.load(p / "coords.npy"))
        self.n_cells = self.coords.shape[0]

        gene_names = np.load(p / "gene_names.npy")
        self.gene_ids = np.array(
            [tokenizer.encode_gene(str(g)) for g in gene_names], dtype=np.int64
        )

        meta = json.loads((p / "meta.json").read_text())
        self.organ_id = tokenizer.encode_metadata("organ", meta.get("organ", "unknown"))
        self.platform_id = tokenizer.encode_metadata("platform", meta.get("platform", "unknown"))

        if not build_subslides:
            self.subslides = []
        elif self.n_cells > target_cells_per_subslide:
            n_clusters = max(1, self.n_cells // target_cells_per_subslide)
            labels = MiniBatchKMeans(
                n_clusters=n_clusters, batch_size=min(10000, self.n_cells),
                max_iter=100, random_state=42, n_init=3,
            ).fit_predict(self.coords)
            self.subslides = [np.where(labels == i)[0] for i in range(n_clusters)]
        else:
            self.subslides = [np.arange(self.n_cells)]

    def _fetch_expression(self, cell_idx: np.ndarray) -> np.ndarray:
        order = np.argsort(cell_idx)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return np.asarray(self.X_mm[cell_idx[order]])[inv]

    def fetch_topk(self, cell_idx: np.ndarray, max_len: int):
        """Return per-cell top-gene panel indices and expression values."""
        expression = self._fetch_expression(cell_idx)
        return select_topk_genes(expression, max_len)

class STDataset(Dataset):
    def __init__(
        self,
        slide_paths: List[str],
        tokenizer: Optional[Tokenizer] = None,
        patch_size: int = 2048,
        max_len: int = 300,
        oversample: int = 4,
        seed_base: int = 0,
        target_cells_per_subslide: int = 0,
        masker=None,
        target_partial_keep_ratio: float = 0.25,
    ):
        self.patch_size = patch_size
        self.max_len = max_len
        self.oversample = oversample
        self.seed_base = seed_base
        self.tokenizer = tokenizer or Tokenizer()
        self.masker = masker
        self.target_partial_keep_ratio = target_partial_keep_ratio
        self._init_online_index(
            slide_paths=slide_paths,
            target_cells_per_subslide=target_cells_per_subslide,
        )

    def _init_online_index(
        self,
        slide_paths: List[str],
        target_cells_per_subslide: int,
    ) -> None:
        self.slides = [
            SlideContainer(path, self.tokenizer, target_cells_per_subslide)
            for path in slide_paths
        ]

        for slide in self.slides:
            slide.subslides = [
                subslide
                for subslide in slide.subslides
                if len(subslide) >= self.patch_size
            ]

        # Build index: (slide_idx, subslide_idx, seed_idx)
        self.subslide_n_seeds = [
            [
                max(
                    1,
                    self.oversample
                    * int(np.ceil(len(subslide) / self.patch_size)),
                )
                for subslide in slide.subslides
            ]
            for slide in self.slides
        ]

        self.index_map: List[tuple] = [
            (si, subi, seed_idx)
            for si, slide in enumerate(self.slides)
            for subi in range(len(slide.subslides))
            for seed_idx in range(self.subslide_n_seeds[si][subi])
        ]

        # seeds[slide_idx][subslide_idx] = array of seed indices (local to subslide)
        self.seeds = [[np.zeros(n, dtype=np.int64) for n in sns] for sns in self.subslide_n_seeds]
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        for si, slide in enumerate(self.slides):
            for subi, sub_idx in enumerate(slide.subslides):
                rng = np.random.default_rng(self.seed_base + epoch * 1_000_003 + si * 1000 + subi)
                sub_coords = slide.coords[sub_idx]
                n_seeds = self.subslide_n_seeds[si][subi]
                local_seeds = fps(sub_coords, n_seeds, rng)
                self.seeds[si][subi] = local_seeds

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> dict:
        si, subi, seed_idx = self.index_map[idx]
        slide = self.slides[si]
        sub_idx = slide.subslides[subi]
        sub_coords = slide.coords[sub_idx]

        local_seed = self.seeds[si][subi][seed_idx]
        d2 = ((sub_coords - sub_coords[local_seed]) ** 2).sum(-1)
        k = min(self.patch_size, len(sub_idx))
        local_patch = np.argpartition(d2, k - 1)[:k]
        cell_idx = sub_idx[local_patch]

        coords = torch.from_numpy(slide.coords[cell_idx]).float()

        context_idx, target_idx = self.masker._mask_single(coords)

        tgt_np = (
            target_idx.numpy()
            if torch.is_tensor(target_idx)
            else np.asarray(target_idx)
        )
        selected_local_indices, selected_values = slide.fetch_topk(
            cell_idx,
            self.max_len,
        )
        gene_ids, values, gene_offsets = pack_gene_inputs(
            slide.gene_ids,
            selected_local_indices,
            selected_values,
        )

        target_partial_gene_ids, target_partial_values, target_partial_offsets = (
            _sample_packed_partial_hint(
                slide.gene_ids,
                selected_local_indices[tgt_np],
                selected_values[tgt_np],
                self.target_partial_keep_ratio,
            )
        )

        sample = {
            "gene_ids": torch.from_numpy(gene_ids),
            "values": torch.from_numpy(values),
            "gene_offsets": torch.from_numpy(gene_offsets),
            "target_partial_gene_ids": torch.from_numpy(
                target_partial_gene_ids
            ),
            "target_partial_values": torch.from_numpy(
                target_partial_values
            ),
            "target_partial_offsets": torch.from_numpy(
                target_partial_offsets
            ),
            "coordinates": coords,
            "context_idx": context_idx,
            "target_idx": target_idx,
            "organ_id": torch.tensor(slide.organ_id, dtype=torch.long),
            "platform_id": torch.tensor(slide.platform_id, dtype=torch.long),
        }
        return sample


def _collate_packed_fields(
    samples,
    gene_ids_key: str,
    values_key: str,
    offsets_key: str,
):
    gene_ids = torch.cat([sample[gene_ids_key] for sample in samples])
    values = torch.cat([sample[values_key] for sample in samples])

    shifted_offsets = []
    gene_base = 0
    for sample in samples:
        shifted_offsets.append(sample[offsets_key] + gene_base)
        gene_base += sample[gene_ids_key].numel()
    offsets = torch.cat(shifted_offsets)

    return gene_ids, values, offsets


def collate_stack(samples):
    """Collate packed gene bags and fixed-shape spatial metadata."""
    gene_ids, values, gene_offsets = _collate_packed_fields(
        samples,
        "gene_ids",
        "values",
        "gene_offsets",
    )
    (
        target_partial_gene_ids,
        target_partial_values,
        target_partial_offsets,
    ) = _collate_packed_fields(
        samples,
        "target_partial_gene_ids",
        "target_partial_values",
        "target_partial_offsets",
    )

    coordinates = torch.stack([sample["coordinates"] for sample in samples])
    context_idx = torch.stack([sample["context_idx"] for sample in samples])
    target_idx = torch.stack([sample["target_idx"] for sample in samples])
    organ_id = torch.stack([sample["organ_id"] for sample in samples])
    platform_id = torch.stack([sample["platform_id"] for sample in samples])

    return {
        "gene_ids": gene_ids,
        "values": values,
        "gene_offsets": gene_offsets,
        "target_partial_gene_ids": target_partial_gene_ids,
        "target_partial_values": target_partial_values,
        "target_partial_offsets": target_partial_offsets,
        "coordinates": coordinates,
        "context_idx": context_idx,
        "target_idx": target_idx,
        "organ_id": organ_id,
        "platform_id": platform_id,
    }
