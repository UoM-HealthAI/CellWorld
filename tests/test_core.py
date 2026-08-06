import torch

from data.dataset import pack_gene_inputs
from data.tokenizer import Tokenizer
from masking.random import RandomMask
from model.cellworld import CellWorld


def test_pack_gene_inputs_drops_zero_expression():
    canonical_gene_ids = torch.tensor([10, 20, 30]).numpy()
    selected_local_indices = torch.tensor([[0, 1], [2, 0]]).numpy()
    selected_values = torch.tensor([[2.0, 0.0], [3.0, 4.0]]).numpy()

    gene_ids, values, offsets = pack_gene_inputs(
        canonical_gene_ids,
        selected_local_indices,
        selected_values,
    )

    assert gene_ids.tolist() == [10, 30, 10]
    assert values.tolist() == [2.0, 3.0, 4.0]
    assert offsets.tolist() == [0, 1]


def test_tokenizer_loads_packaged_vocabularies():
    tokenizer = Tokenizer()

    assert tokenizer.gene_vocab_size > 1
    assert tokenizer.organ_vocab_size > 0
    assert tokenizer.platform_vocab_size > 0
    assert tokenizer.encode_gene("not-a-real-gene") == tokenizer.pad_token_id


def test_random_mask_partitions_every_cell():
    torch.manual_seed(0)
    coordinates = torch.zeros(10, 2)
    context_indices, target_indices = RandomMask(0.6)._mask_single(coordinates)

    combined = torch.cat([context_indices, target_indices])
    assert context_indices.numel() == 4
    assert target_indices.numel() == 6
    assert torch.equal(combined.sort().values, torch.arange(10))


def test_tiny_model_forward_and_backward():
    cfg = {
        "vocab": {
            "gene_vocab_size": 16,
            "organ_vocab_size": 2,
            "platform_vocab_size": 2,
            "gene_pad_id": 0,
        },
        "model": {
            "embed_dim": 8,
            "encoder_depth": 1,
            "encoder_heads": 2,
            "predictor_depth": 1,
            "predictor_heads": 2,
            "predictor_dim": 8,
            "mlp_ratio": 2.0,
            "dropout": 0.0,
            "spatial_encoding": {
                "normalize": "center_scale",
                "alibi_scale": 1.0,
            },
        },
    }
    batch = {
        "gene_ids": torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]),
        "values": torch.ones(8),
        "gene_offsets": torch.tensor([0, 2, 4, 6]),
        "target_partial_gene_ids": torch.tensor([5, 7]),
        "target_partial_values": torch.ones(2),
        "target_partial_offsets": torch.tensor([0, 1]),
        "coordinates": torch.tensor(
            [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]
        ),
        "context_idx": torch.tensor([[0, 1]]),
        "target_idx": torch.tensor([[2, 3]]),
        "organ_id": torch.tensor([1]),
        "platform_id": torch.tensor([1]),
    }

    model = CellWorld(cfg)
    loss = model(batch)["loss"]
    loss.backward()

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert any(
        parameter.grad is not None
        for parameter in model.context_encoder.parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.target_encoder.parameters()
    )
