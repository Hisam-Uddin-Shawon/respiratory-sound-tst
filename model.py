"""RespiratoryTST: a small Transformer encoder for sequences of audio patches."""
import math

import torch
from torch import nn


def sinusoidal_encoding(max_length, d_model):
    position = torch.arange(max_length).unsqueeze(1)
    scale = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    encoding = torch.zeros(max_length, d_model)
    encoding[:, 0::2] = torch.sin(position * scale)
    encoding[:, 1::2] = torch.cos(position * scale)
    return encoding


def masked_mean(x, mask):
    """Average over the real patches only. The mask is True at padded positions."""
    valid = (~mask).unsqueeze(-1).float()
    return (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)


class RespiratoryTST(nn.Module):
    def __init__(self, input_dim, d_model=64, n_heads=4, n_layers=2, ff_dim=128,
                 dropout=0.3, n_classes=4, max_length=1000):
        super().__init__()
        # input_dim: 100 or 500 for raw patches, 64 for log-mel
        self.patch_embedding = nn.Linear(input_dim, d_model)
        # fixed encoding, not learned
        self.register_buffer("positional_encoding", sinusoidal_encoding(max_length, d_model))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x, mask):
        # (batch, patches, input_dim) -> (batch, patches, 64)
        x = self.patch_embedding(x) + self.positional_encoding[:x.size(1)]
        # padded patches are ignored in the attention
        x = self.encoder(x, src_key_padding_mask=mask)
        # one vector per cycle -> 4 class scores
        return self.classifier(masked_mean(x, mask))
