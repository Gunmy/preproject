"""S-DeepONet parts for our DeepONet.

Port of the sequential branch from "Sequential Deep Operator Networks
(S-DeepONet) for predicting full-field solutions under time-dependent
loads" (He, Kushwaha, Park, Koric, Abueidda and Jasiuk, Engineering
Applications of AI 127, 2024, arXiv 2306.08218). The authors' code is
Keras through DeepXDE, one script per example and recurrent type:
https://github.com/Jasiuk-Research-Group/S-DeepONet, file
"Heat transfer example/DeepXDE_GRU.py"; the LSTM scripts differ only
in the layer class. Their branch is

    RNN 256 (sequence) -> RNN 128 (last state) -> RepeatVector(101)
    -> RNN 128 (sequence) -> RNN 256 (sequence)
    -> TimeDistributed Dense(1) -> Flatten,

so the branch output is one value per repeated step and the latent
width p equals the number of repeats, 101 in the paper. Here the
decoder repeats p times and the readout is Linear(units[3], n_vars)
per step, transposed and flattened to (batch, n_vars * p); with one
variable this is the authors' branch exactly. The paper's ReLU trunk is
not used: the notebooks pair the branch with their own trunk (the time
trunk for Weather, the station trunk for USHCN). The combine is
DeepXDE's dot product with bias, which is our DotProduct from
src.deeponet.

Defaults are the paper's values. Build it in the notebook as

    DeepONet(
        branch=SequentialBranch(N_VARS, p=P, cell="gru",
                                units=(128, 64, 64, 128)),
        trunk=nn.Sequential(mlp([1] + [TRUNK] * 3 + [P]), nn.Tanh()),
        combine=DotProduct(N_VARS, P),
    )
"""

import torch
from torch import nn


class SequentialBranch(nn.Module):
    """S-DeepONet branch: RNN encoder-decoder with a per-step linear
    readout.

    Parameters
    ----------
    n_vars : int, variables in the window and in the output
    p : int, latent width per output variable, the number of decoder
        steps
    cell : str, "gru" or "lstm"
    units : tuple[int, int, int, int], widths of the two encoder and
        two decoder layers
    n_inputs : int, channels of x; n_vars unless the data has extra
        channels
    """

    def __init__(
        self,
        n_vars: int,
        p: int,
        cell: str = "gru",
        units: tuple[int, int, int, int] = (256, 128, 128, 256),
        n_inputs: int | None = None,
    ):
        super().__init__()
        self.p = p
        rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.encoder1 = rnn(n_inputs or n_vars, units[0], batch_first=True)
        self.encoder2 = rnn(units[0], units[1], batch_first=True)
        self.decoder1 = rnn(units[1], units[2], batch_first=True)
        self.decoder2 = rnn(units[2], units[3], batch_first=True)
        self.head = nn.Linear(units[3], n_vars)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (batch, lookback, n_vars) -> (batch, n_vars * p)"""
        h, _ = self.encoder1(x)
        h, _ = self.encoder2(h)
        h, _ = self.decoder1(h[:, -1:].expand(-1, self.p, -1))
        h, _ = self.decoder2(h)
        out = self.head(h)
        return out.transpose(1, 2).flatten(1)
