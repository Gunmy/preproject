"""A small S-NOT, for comparing the design at the other models' size.

The authors' S-NOT branch has a fixed 256/128/128/256 GRU stack (about
1.2 million parameters in all). This file provides the one part that has
to change to build the same design at the other models' size: a branch
with a single stacked GRU of a chosen width. Everything after the GRU
is the authors' code,
imported from src.attention_deeponet: the linear map to the embedding,
the sqrt(embed_dim) scaling, the sinusoidal positional encoding mixed in
by one linear layer, and the pre-norm self-attention blocks. The trunk
(AttentionTruck) and the cross-attention combine (AttentionCombine) are
reused unchanged with a smaller embed_dim.

Build it in the notebook as

    DeepONet(
        branch=MiniAttentionBranch(N_VARS, LOOKBACK, hidden=32, embed_dim=32),
        trunk=AttentionTruck(embed_dim=32, in_channels=1),
        combine=AttentionCombine(embed_dim=32, cross_attn_layers=1,
                                 num_heads=1, out_channels=N_VARS),
    )
"""

import math

import torch
from torch import nn

from src.attention_deeponet import (
    SelfAttentionBlocks,
    sinusoidal_positional_encoding,
)


class MiniAttentionBranch(nn.Module):
    """S-NOT branch with one stacked GRU of width `hidden`.

    Parameters
    ----------
    n_vars : int, variables in the window
    lookback : int, window length, fixes the positional encoding
    hidden : int, GRU state size
    embed_dim : int, token width handed to the attention blocks
    self_attn_layers : int, pre-norm self-attention blocks
    num_heads : int, attention heads per block
    gru_layers : int, stacked GRU layers of equal width
    n_inputs : int, channels of x; n_vars unless the data has extra
        channels
    """

    def __init__(
        self,
        n_vars: int,
        lookback: int,
        hidden: int = 32,
        embed_dim: int = 32,
        self_attn_layers: int = 1,
        num_heads: int = 1,
        gru_layers: int = 1,
        n_inputs: int | None = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.gru = nn.GRU(
            n_inputs or n_vars, hidden, num_layers=gru_layers, batch_first=True
        )
        self.time_distributed = nn.Linear(hidden, embed_dim)
        self.weighted_sum = nn.Linear(2 * embed_dim, embed_dim, bias=False)
        self.register_buffer(
            "pos_encoding",
            sinusoidal_positional_encoding(lookback, embed_dim)[None],
            persistent=False,
        )
        self.attention_blocks = SelfAttentionBlocks(
            width=embed_dim, heads=num_heads, layers=self_attn_layers
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (batch, lookback, n_vars) -> (batch, lookback, embed_dim)"""
        out, _ = self.gru(x)
        x = self.time_distributed(out) * math.sqrt(self.embed_dim)
        position = self.pos_encoding.expand(len(x), -1, -1)
        x = self.weighted_sum(torch.cat([x, position], dim=-1))
        return self.attention_blocks(x)
