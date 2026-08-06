import torch
import torch.nn as nn
from omegaconf import OmegaConf

from model.cellworld import CellWorld
from model.pos_encoding import normalize_positions


class CellWorldFinetuneModel(nn.Module):
    def __init__(self, pretrained_model, head):
        super().__init__()
        self.cell_encoder = pretrained_model.cell_encoder
        self.metadata = pretrained_model.metadata
        self.context_encoder = pretrained_model.context_encoder
        self.normalize_mode = pretrained_model.normalize_mode
        self.embed_dim = pretrained_model.embed_dim
        self.head = head

    @classmethod
    def from_pretrained_checkpoint(cls, checkpoint_path, head):
        blob = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        architecture = OmegaConf.to_container(
            OmegaConf.create(blob["config"]), resolve=True
        )
        pretrained_model = CellWorld(architecture)
        pretrained_model.load_state_dict(blob["model"])
        return cls(pretrained_model, head), architecture

    @classmethod
    def from_architecture(cls, architecture, head):
        return cls(CellWorld(architecture), head)

    def encode(self, batch):
        batch_size, num_cells = batch["coordinates"].shape[:2]
        flat_tokens = self.cell_encoder(
            batch["gene_ids"], batch["values"], batch["gene_offsets"]
        )
        tokens = flat_tokens.view(batch_size, num_cells, self.embed_dim)
        tokens = tokens + self.metadata(
            batch["organ_id"], batch["platform_id"]
        ).unsqueeze(1)
        coordinates = normalize_positions(
            batch["coordinates"], self.normalize_mode
        )
        return self.context_encoder(tokens, coordinates=coordinates)

    def forward(self, batch):
        return self.head(self.encode(batch))

    def parameter_groups(self, encoder_lr, head_lr):
        encoder_parameters = [
            parameter
            for name, parameter in self.named_parameters()
            if not name.startswith("head.")
        ]
        return [
            {"params": encoder_parameters, "lr": encoder_lr},
            {
                "params": list(self.head.parameters()),
                "lr": head_lr,
            },
        ]
