import torch.nn as nn


def build_head(input_dim, output_dim, head_type, hidden_dim, dropout):
    if head_type == "linear":
        return nn.Linear(input_dim, output_dim)
    if head_type == "mlp":
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
    raise ValueError(f"unknown head_type: {head_type}")
