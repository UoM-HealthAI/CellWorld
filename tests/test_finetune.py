import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("scanpy")
anndata = pytest.importorskip("anndata")
pytest.importorskip("hilbertcurve")

from data.tokenizer import Tokenizer
from finetune.data import (
    H5ADPatchDataset,
    collate_finetune,
)
from finetune.tasks import build_task
from finetune.trainer import _loss_scale


class IndexTask:
    def targets(self, adata, indices):
        return torch.from_numpy(indices.astype(np.int64, copy=False))


def _write_slide(tmp_path):
    expression = np.arange(1, 33, dtype=np.float32).reshape(8, 4)
    obs = pd.DataFrame(index=[f"cell-{index}" for index in range(8)])
    obs["custom_label"] = ["a", "a", "b", "b", "a", "a", "b", "b"]
    adata = anndata.AnnData(expression, obs=obs)
    adata.var_names = ["G1", "G2", "G3", "G4"]
    adata.obsm["spatial"] = np.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [3.0, 1.0],
        ],
        dtype=np.float32,
    )
    adata.uns["organ"] = "unknown"
    adata.uns["platform"] = "unknown"
    adata.obsm["custom_niche"] = np.tile(
        np.asarray([[1.0, 2.0]], dtype=np.float32),
        (8, 1),
    )
    path = tmp_path / "slide.h5ad"
    adata.write_h5ad(path)
    return path


def test_hilbert_sampling_is_exhaustive(tmp_path):
    dataset = H5ADPatchDataset(
        [_write_slide(tmp_path)],
        Tokenizer(),
        IndexTask(),
        patch_size=5,
        max_len=4,
        spatial_key="spatial",
        with_targets=True,
    )

    samples = [dataset[index] for index in range(len(dataset))]
    covered = torch.cat([sample["cell_indices"] for sample in samples])

    assert [len(sample["cell_indices"]) for sample in samples] == [5, 3]
    assert torch.equal(covered.sort().values, torch.arange(8))
    batch = collate_finetune([samples[0]])
    assert batch["model_batch"]["coordinates"].shape == (1, 5, 2)
    assert batch["targets"].shape == (1, 5)


def test_knn_sampling_is_epoch_resampled(tmp_path):
    dataset = H5ADPatchDataset(
        [_write_slide(tmp_path)],
        Tokenizer(),
        IndexTask(),
        patch_size=4,
        max_len=4,
        spatial_key="spatial",
        with_targets=True,
        patch_sampler="knn",
        sampler_options={"oversample": 2},
        seed_base=42,
    )

    epoch_zero = [
        dataset.patch_sampler[index][1] for index in range(len(dataset))
    ]
    dataset.set_epoch(1)
    epoch_one = [
        dataset.patch_sampler[index][1] for index in range(len(dataset))
    ]

    assert len(dataset) == 4
    assert all(len(cell_indices) == 4 for cell_indices in epoch_zero)
    assert any(
        not np.array_equal(first, second)
        for first, second in zip(epoch_zero, epoch_one)
    )


def test_tasks_use_user_supplied_target_key(tmp_path):
    path = _write_slide(tmp_path)
    annotation = build_task(
        "annotation",
        "custom_dataset",
        [path],
        "custom_label",
    )
    niche = build_task(
        "niche_prediction",
        "custom_dataset",
        [path],
        "custom_niche",
    )

    assert annotation.state.output_names == ("a", "b")
    assert niche.output_dim == 2
    assert niche.state.target_key == "custom_niche"


def test_ddp_loss_scale_is_globally_cell_weighted():
    global_cell_count = torch.tensor(8.0)
    rank_zero_scale = _loss_scale(3, global_cell_count, world_size=2)
    rank_one_scale = _loss_scale(5, global_cell_count, world_size=2)

    assert rank_zero_scale.item() / 2 == pytest.approx(3 / 8)
    assert rank_one_scale.item() / 2 == pytest.approx(5 / 8)
