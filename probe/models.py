import torch.nn as nn
import torch.nn.functional as F


class AnnotationProbe(nn.Module):
    def __init__(self, d_model, n_classes):
        super().__init__()
        self.linear = nn.Linear(d_model, n_classes)

    def forward(self, features):
        return self.linear(features)

    def loss(self, features, labels):
        return F.cross_entropy(self(features), labels)


class NicheProbe(nn.Module):
    def __init__(self, d_model, n_cell_types):
        super().__init__()
        self.linear = nn.Linear(d_model, n_cell_types, bias=False)

    def forward(self, features):
        scores = F.softplus(self.linear(features)) + 1e-8
        return scores / scores.sum(dim=-1, keepdim=True)

    def loss(self, features, labels):
        return F.mse_loss(self(features), labels)
