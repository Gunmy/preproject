"""Our own DeepONet, assembled from three swappable modules.

    branch:  x (batch, lookback, n_vars)  -> (batch, n_vars * p)
    trunk:   t (batch, horizon, 1)        -> (batch, horizon, p)
    combine: (branch out, trunk out)      -> (batch, horizon, n_vars)

p is the latent width all three must agree on. Build the parts in the
notebook and pass them to DeepONet, so an experiment that changes the
branch net changes one argument. mlp() builds a fully connected branch
or trunk. The sequence branches are in src.s_deeponet and
src.s_not_mini, the S-NOT trunk and combine in src.attention_deeponet,
and the station trunk and combine of the USHCN experiments in their
notebooks.
"""

import torch
from torch import nn

from src.models import ForecastModel


def mlp(sizes: list[int], activation=nn.Tanh) -> nn.Sequential:
    """Fully connected net with an activation after every layer but the
    last. sizes = [in, hidden, ..., out].
    """
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class DotProduct(nn.Module):
    """The standard DeepONet combination: dot product over the latent
    dimension, one bias per output variable.

    Parameters
    ----------
    n_vars : int, number of output variables
    p : int, latent width
    """

    def __init__(self, n_vars: int, p: int):
        super().__init__()
        self.n_vars, self.p = n_vars, p
        self.bias = nn.Parameter(torch.zeros(n_vars))

    def forward(self, b: torch.Tensor, tr: torch.Tensor) -> torch.Tensor:
        """b (batch, n_vars * p), tr (batch, horizon, p)
        -> (batch, horizon, n_vars)
        """
        b = b.view(-1, self.n_vars, self.p)
        return torch.einsum("bvp,bhp->bhv", b, tr) + self.bias


class DeepONet(ForecastModel):
    """branch, trunk and combine are any modules with the shapes in the
    module docstring.
    """

    def __init__(
        self, branch: nn.Module, trunk: nn.Module, combine: nn.Module
    ):
        super().__init__()
        self.branch = branch
        self.trunk = trunk
        self.combine = combine

    def forward(self, x, t):
        return self.combine(self.branch(x), self.trunk(t))

    def describe(self) -> dict:
        return super().describe() | {
            "branch": repr(self.branch),
            "trunk": repr(self.trunk),
            "combine": repr(self.combine),
        }
