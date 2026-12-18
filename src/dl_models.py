import torch
import torch.nn as nn


class TabularMLP(nn.Module):
    """Deep MLP with BatchNorm, GELU, and Dropout for tabular medical risk."""

    def __init__(self, input_dim, hidden_dims=(128, 64, 32), dropout=0.25):
        super().__init__()
        layers = []
        in_features = input_dim

        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_features, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_features = h_dim

        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(1)
    