"""S-NOT, the Sequential Neural Operator Transformer, as DeepONet parts.

Liu, Q. et al., "Sequential Neural Operator Transformer for High-Fidelity
Surrogates of Time-Dependent Non-linear Partial Differential Equations",
2025, arXiv:2507.03272, and "Sequential deep operator neural networks for
plastic and thermo-viscoplastic transient material behavior", Int. J.
Plasticity 201 (2026) 104689. Code: https://github.com/QibangLiu/SNOT
(no license file; used here for research with attribution).

The attention blocks, the NeRF-style positional encoding and the
sinusoidal encoding are copied from that repository. The authors'
full-size branch (one to four GRUs of the fixed widths 256, 128, 128
and 256) is not here; the notebooks use MiniAttentionBranch from
src.s_not_mini, the same design with their two-GRU stack at a chosen
width. What changed to fit our protocol:

- the three parts are separate modules for DeepONet(branch, trunk,
  combine) in src.deeponet, so the trunk no longer owns the branch,
- the query points are the horizon times t, which the loader already
  hands out with a batch axis, so the trunk does not repeat them,
- the positional encoding is a registered buffer, so it follows the
  model to the GPU and needs no global device,
- the residual blocks expose reset_parameters(), so ForecastModel.fit()
  can re-initialise the attention weights from the seed,
- their L1 loss and learning-rate schedule are not used; every model in
  the notebooks trains with the shared loop (MSE, fixed learning rate),
- the number of frequency bands of the NeRF encoding, fixed at 15 in
  their code, is an argument of the trunk (bands, default 15).

Shapes: branch (batch, lookback, n_vars) -> (batch, lookback, embed_dim)
tokens; trunk (batch, horizon, 1) -> (batch, horizon, embed_dim)
queries; combine (tokens, queries) -> (batch, horizon, n_vars).

Original header of the copied code:
Copyright (c) Qibang Liu 2025. All Rights Reserved.
Author: Qibang Liu <qibang@illinois.edu>, National Center for
Supercomputing Applications, University of Illinois at Urbana-Champaign.
Created 2025-01-15. The positional encoding is based on
https://github.com/openai/shap-e/blob/main/shap_e/models/nn/encoding.py
"""

import math
from functools import lru_cache
from typing import Optional

import torch
import torch.nn as nn


def posenc_nerf(x: torch.Tensor, min_deg: int = 0, max_deg: int = 15) -> torch.Tensor:
    """
    Concatenate x and its positional encodings, following NeRF.

    Reference: https://arxiv.org/pdf/2210.04628.pdf
    """
    if min_deg == max_deg:
        return x
    scales = get_scales(min_deg, max_deg, x.dtype, x.device)
    *shape, dim = x.shape
    xb = (x.reshape(-1, 1, dim) * scales.view(1, -1, 1)).reshape(*shape, -1)
    assert xb.shape[-1] == dim * (max_deg - min_deg)
    emb = torch.cat([xb, xb + math.pi / 2.0], axis=-1).sin()
    return torch.cat([x, emb], dim=-1)


@lru_cache
def get_scales(
    min_deg: int,
    max_deg: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return 2.0 ** torch.arange(min_deg, max_deg, device=device, dtype=dtype)


def encode_position(version: str, *, position: torch.Tensor):
    if version == "v1":
        freqs = get_scales(0, 10, position.dtype, position.device).view(1, -1)
        freqs = position.reshape(-1, 1) * freqs
        return torch.cat([freqs.cos(), freqs.sin()], dim=1).reshape(*position.shape[:-1], -1)
    elif version == "nerf":
        return posenc_nerf(position, min_deg=0, max_deg=15)
    else:
        raise ValueError(version)


def position_encoding_channels(version: Optional[str] = None) -> int:
    if version is None:
        return 1
    return encode_position(version, position=torch.zeros(1, 1)).shape[-1]

class MLP(nn.Module):
    def __init__(self, width: int, in_channels: Optional[int] = None, out_channels: Optional[int] = None):
        super().__init__()
        if in_channels is None:
            in_channels = width
        if out_channels is None:
            out_channels = width
        self.width = width
        self.c_fc = nn.Linear(in_channels, width * 4)
        self.c_proj = nn.Linear(width * 4, out_channels)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class ResidualCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        dropout=0.0,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=width, num_heads=heads, batch_first=True, dropout=dropout)
        self.ln_1 = nn.LayerNorm(width)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = MLP(width=width)
        self.ln_3 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)  # Dropout for MLP output

    def forward(self, x: torch.Tensor, kv: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None):
        q = self.ln_1(x)
        kv = self.ln_2(kv)
        x = x + self.attn(q, kv, kv, key_padding_mask)[0]
        x = x + self.dropout(self.mlp(self.ln_3(x)))
        return x

    def reset_parameters(self):
        self.attn._reset_parameters()


class ResidualAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        heads: int,
        dropout=0.0,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=width, num_heads=heads, batch_first=True, dropout=dropout)
        self.ln_1 = nn.LayerNorm(width)
        self.mlp = MLP(width=width)
        self.ln_2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)  # Dropout for MLP output

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        qkv = self.ln_1(x)
        x = x + self.attn(qkv, qkv, qkv, key_padding_mask)[0]
        x = x + self.dropout(self.mlp(self.ln_2(x)))
        return x

    def reset_parameters(self):
        self.attn._reset_parameters()


class SelfAttentionBlocks(nn.Module):
    def __init__(
        self,
        *,
        width: int,
        heads: int,
        layers: int,
        dropout=0.0,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList(
            [
                ResidualAttentionBlock(
                    width=width,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        for block in self.resblocks:
            x = block(x, key_padding_mask)
        return x


class CrossAttentionBlocks(nn.Module):
    """
    Only does cross attention
    """

    def __init__(
        self,
        *,
        width: int,
        heads: int,
        layers: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.ModuleList(
            [
                ResidualCrossAttentionBlock(
                    width=width,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(layers)
            ]
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        for block in self.resblocks:
            q = block(q, kv, key_padding_mask=key_padding_mask)
        return q


def sinusoidal_positional_encoding(length, d_model):
    """Positional encoding for transformer models using PyTorch.
    Args:
      length: Length of the sequence.
      d_model: Depth of the model. Must be an even number.
    Returns:
      pos_encoding: Positional encoding of shape (length, depth).
    """
    depth = d_model // 2
    pos_encoding = torch.zeros(length, d_model)
    positions = torch.arange(length).unsqueeze(1).float()  # (seq, 1)
    depths = torch.arange(depth).unsqueeze(0) / depth  # (1, depth)

    angle_rates = 1 / (10000 ** depths)  # (1, depth)
    angle_rads = positions * angle_rates  # (pos, depth)

    pos_encoding[:, 0::2] = torch.sin(angle_rads)  # even indices
    pos_encoding[:, 1::2] = torch.cos(angle_rads)  # odd indices

    return pos_encoding



class AttentionTruck(nn.Module):
    def __init__(self,  embed_dim=64, in_channels=1, emd_version="nerf", bands=15):
        # bands: the frequencies 2^0 to 2^(bands - 1) of the NeRF encoding,
        # 15 in the authors' code
        super(AttentionTruck, self).__init__()
        self.emd_version = emd_version
        self.bands = bands
        d = position_encoding_channels(emd_version)
        if emd_version == "nerf":
            d = 1 + 2 * bands  # the input, a sine and a cosine per band

        self.Q_encoder = nn.Sequential(nn.Linear(d*in_channels, 2*embed_dim),
                                       nn.SiLU(),
                                       nn.Linear(2*embed_dim, 2*embed_dim),
                                       nn.SiLU(),
                                       nn.Linear(2*embed_dim, embed_dim)
                                       )


    def forward(self, x):
        """
        x: (nx, nd)
        """
        if self.emd_version == "nerf":
            x = posenc_nerf(x, min_deg=0, max_deg=self.bands)
        else:
            x = encode_position(self.emd_version, position=x)
        x = self.Q_encoder(x)
        return x

class AttentionCombine(nn.Module):
    def __init__(self, embed_dim=64, cross_attn_layers=4, num_heads=4, out_channels=2):
        super(AttentionCombine, self).__init__()

        self.cross_att_blocks = CrossAttentionBlocks(
        width=embed_dim, heads=num_heads, layers=cross_attn_layers)

        self.output_proj = nn.Sequential(nn.Linear(embed_dim, 2*embed_dim),
            nn.SiLU(),
            nn.Linear(2*embed_dim, 2*embed_dim),
            nn.SiLU(),
            nn.Linear(2*embed_dim, out_channels)
            )

    def forward(self, b: torch.Tensor, tr: torch.Tensor) -> torch.Tensor:
        x = self.cross_att_blocks(tr, b)
        x = self.output_proj(x)
        return x

