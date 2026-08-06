import math

import numpy as np
from hilbertcurve.hilbertcurve import HilbertCurve
from sklearn.cluster import MiniBatchKMeans

from data.dataset import fps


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


class PatchSampler:
    """Common interface for constructing spatial finetuning patches."""

    def __init__(self, coordinates, patch_size, *, seed_base=0):
        self.coordinates = coordinates
        self.patch_size = int(patch_size)
        self.seed_base = int(seed_base)

    def set_epoch(self, epoch):
        """Refresh epoch-dependent sampling state when needed."""


class HilbertPatchSampler(PatchSampler):
    """Deterministic, exhaustive, non-overlapping patches."""

    def __init__(self, coordinates, patch_size, *, seed_base=0):
        super().__init__(coordinates, patch_size, seed_base=seed_base)
        self.patches = []
        for slide_index, slide_coordinates in enumerate(coordinates):
            order = hilbert_order(slide_coordinates)
            for start in range(0, len(order), self.patch_size):
                self.patches.append(
                    (slide_index, order[start : start + self.patch_size])
                )

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        return self.patches[index]


def _spatial_subslides(coordinates, target_cells_per_subslide):
    n_cells = len(coordinates)
    if target_cells_per_subslide <= 0 or n_cells <= target_cells_per_subslide:
        return [np.arange(n_cells)]

    n_clusters = max(1, n_cells // target_cells_per_subslide)
    labels = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=min(10000, n_cells),
        max_iter=100,
        random_state=42,
        n_init=3,
    ).fit_predict(coordinates)
    return [
        indices
        for index in range(n_clusters)
        if len(indices := np.where(labels == index)[0]) > 0
    ]


class KNNPatchSampler(PatchSampler):
    """Epoch-resampled KNN patches around farthest-point seeds."""

    def __init__(
        self,
        coordinates,
        patch_size,
        *,
        seed_base=0,
        oversample=2,
        target_cells_per_subslide=50000,
    ):
        super().__init__(coordinates, patch_size, seed_base=seed_base)
        self.oversample = int(oversample)
        self.target_cells_per_subslide = int(target_cells_per_subslide)
        if self.oversample < 1:
            raise ValueError("KNN oversample must be positive")
        if self.target_cells_per_subslide < 0:
            raise ValueError(
                "KNN target_cells_per_subslide must be non-negative"
            )

        self.subslides = [
            _spatial_subslides(slide_coordinates, self.target_cells_per_subslide)
            for slide_coordinates in coordinates
        ]
        self.seed_counts = [
            [
                min(
                    len(subslide),
                    self.oversample
                    * math.ceil(len(subslide) / self.patch_size),
                )
                for subslide in slide_subslides
            ]
            for slide_subslides in self.subslides
        ]
        self.index_map = [
            (slide_index, subslide_index, seed_index)
            for slide_index, slide_subslides in enumerate(self.subslides)
            for subslide_index in range(len(slide_subslides))
            for seed_index in range(
                self.seed_counts[slide_index][subslide_index]
            )
        ]
        self.seeds = [
            [
                np.zeros(seed_count, dtype=np.int64)
                for seed_count in slide_seed_counts
            ]
            for slide_seed_counts in self.seed_counts
        ]
        self.set_epoch(0)

    def set_epoch(self, epoch):
        for slide_index, slide_coordinates in enumerate(self.coordinates):
            for subslide_index, cell_indices in enumerate(
                self.subslides[slide_index]
            ):
                rng = np.random.default_rng(
                    self.seed_base
                    + int(epoch) * 1_000_003
                    + slide_index * 1000
                    + subslide_index
                )
                self.seeds[slide_index][subslide_index] = fps(
                    slide_coordinates[cell_indices],
                    self.seed_counts[slide_index][subslide_index],
                    rng,
                )

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, index):
        slide_index, subslide_index, seed_index = self.index_map[index]
        subslide = self.subslides[slide_index][subslide_index]
        subslide_coordinates = self.coordinates[slide_index][subslide]
        seed = self.seeds[slide_index][subslide_index][seed_index]
        squared_distances = (
            (subslide_coordinates - subslide_coordinates[seed]) ** 2
        ).sum(axis=-1)
        patch_size = min(self.patch_size, len(subslide))
        local_patch = np.argpartition(
            squared_distances,
            patch_size - 1,
        )[:patch_size]
        return slide_index, subslide[local_patch]


PATCH_SAMPLERS = {
    "hilbert": HilbertPatchSampler,
    "knn": KNNPatchSampler,
}


def build_patch_sampler(
    name,
    coordinates,
    patch_size,
    *,
    seed_base=0,
    options=None,
):
    try:
        sampler_type = PATCH_SAMPLERS[name]
    except KeyError as error:
        raise ValueError(f"unknown patch sampler: {name}") from error
    return sampler_type(
        coordinates,
        patch_size,
        seed_base=seed_base,
        **(options or {}),
    )
