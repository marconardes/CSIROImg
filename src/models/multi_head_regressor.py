from __future__ import annotations

import timm
import torch
from torch import nn


class MultiHeadRegressor(nn.Module):
    """Backbone encoder followed by a single linear head for multi-target regression."""

    def __init__(
        self,
        backbone: str,
        num_targets: int,
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        in_features = self.encoder.num_features
        head_layers = []
        if dropout > 0:
            head_layers.append(nn.Dropout(p=dropout))
        head_layers.append(nn.Linear(in_features, num_targets))
        self.head = nn.Sequential(*head_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.head(features)
