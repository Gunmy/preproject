"""Base class for every forecasting model, plus parameter-free baselines.

A model maps a batch from src.data to a forecast:

    forward(x, t) -> (batch, horizon, n_vars)
    x: (batch, lookback, n_vars)   observed window
    t: (batch, horizon, 1)         query times, ignored by models that
                                   do not use them

Subclasses implement forward() only. fit(), fit_or_load(), predict(),
describe(), save() and load() are shared. Baselines inherit from
Baseline, whose fit() does nothing and is never cached.

fit() and predict() record their wall-clock time in fit_seconds and
predict_seconds, so training and inference cost end up in describe()
next to the parameter count.
"""

import copy
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader


def masked_mse(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the targets that exist. NaN in y marks a
    target with no true value (USHCN); without NaN this is MSELoss."""
    mask = ~torch.isnan(y)
    return ((pred - y)[mask] ** 2).mean()


class ForecastModel(torch.nn.Module):
    """Base for every model. Subclasses implement forward()."""

    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.fit_settings: dict = {}
        self.history: list[dict] = []
        self.fit_seconds = 0.0
        self.predict_seconds = 0.0

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """One batch of forecasts.

        Parameters
        ----------
        x : (batch, lookback, n_vars)
        t : (batch, horizon, 1)

        Returns
        -------
        torch.Tensor, (batch, horizon, n_vars)
        """
        raise NotImplementedError

    def fit(
        self,
        train: DataLoader,
        val: DataLoader,
        epochs: int = 20,
        lr: float = 1e-3,
        patience: int = 3,
        seed: int = 0,
        weight_decay: float = 0.0,
    ) -> list[dict]:
        """Train with Adam on MSE (over the targets that exist, see
        masked_mse) at a constant learning rate, with early stopping on
        the validation loss.

        Weights are re-initialised from the seed first, so calling fit
        twice with the same seed gives the same model. Training stops
        when the validation loss has not reached a new best for
        `patience` epochs, and the best weights are restored. A fit that
        diverges (a loss that is not finite) stops at that epoch; if it
        never had a finite validation loss, the initial weights are
        restored. Uses the GPU if there is one.

        Parameters
        ----------
        train, val : DataLoaders of (x, t, y) from src.data
        epochs : int, upper limit on epochs
        lr : float, Adam learning rate
        patience : int, epochs without a new best validation loss
        seed : int, for weight init and shuffle order
        weight_decay : float, decoupled weight decay (AdamW); 0, the
            default, is plain Adam

        Returns
        -------
        list of dicts, one per epoch run:
            {"epoch": int, "train_loss": float, "val_loss": float}
        """
        start = time.perf_counter()
        torch.manual_seed(seed)
        for module in self.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.to(self.device)
        self.fit_settings = {
            "epochs": epochs,
            "lr": lr,
            "patience": patience,
            "seed": seed,
            "weight_decay": weight_decay,
        }

        optimizer = torch.optim.AdamW(
            self.parameters(), lr=lr, weight_decay=weight_decay
        )
        loss_fn = masked_mse
        history = []
        # until an epoch gives a finite validation loss, the initial
        # weights are the ones to restore
        best_loss, best_epoch = math.inf, 0
        best_state = copy.deepcopy(self.state_dict())

        for epoch in range(1, epochs + 1):
            self.train()
            total = 0.0
            for x, t, y in train:
                x, t, y = (a.to(self.device) for a in (x, t, y))
                optimizer.zero_grad()
                loss = loss_fn(self(x, t), y)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(x)
            train_loss = total / len(train.dataset)
            val_loss = self.loss(val, loss_fn)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }
            )
            print(
                f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}"
            )

            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(self.state_dict())
            elif epoch - best_epoch >= patience:
                break
            if not math.isfinite(val_loss):
                break  # diverged: the weights cannot recover

        self.load_state_dict(best_state)
        self.history = history
        self.fit_seconds = time.perf_counter() - start
        return history

    def plot_training(self) -> plt.Figure:
        """Train and validation loss per epoch from the last fit()."""
        epochs = [h["epoch"] for h in self.history]
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(epochs, [h["train_loss"] for h in self.history], label="train")
        ax.plot(epochs, [h["val_loss"] for h in self.history], label="val")
        ax.set_xlabel("epoch")
        ax.set_ylabel("MSE (scaled)")
        ax.set_yscale("log")
        ax.set_title(type(self).__name__)
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    def loss(self, loader: DataLoader, loss_fn) -> float:
        """Mean loss over a loader, no gradients. Used for validation."""
        self.eval()
        total = 0.0
        with torch.no_grad():
            for x, t, y in loader:
                x, t, y = (a.to(self.device) for a in (x, t, y))
                total += loss_fn(self(x, t), y).item() * len(x)
        return total / len(loader.dataset)

    def predict(self, loader: DataLoader) -> np.ndarray:
        """Forecast every window in the loader's dataset, in order.

        Iterates the dataset unshuffled whatever the loader does, so the
        result lines up with loader.dataset.y. The time taken is kept in
        predict_seconds.

        Returns
        -------
        np.ndarray, (n_windows, horizon, n_vars), scaled units, CPU
        """
        start = time.perf_counter()
        batches = DataLoader(loader.dataset, loader.batch_size)
        self.eval()
        with torch.no_grad():
            preds = [
                self(x.to(self.device), t.to(self.device)).cpu().numpy()
                for x, t, _ in batches
            ]
        self.predict_seconds = time.perf_counter() - start
        return np.concatenate(preds)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def describe(self) -> dict:
        """Class name, size, timing and fit settings, for the run JSON.
        Subclasses add their own hyperparameters. predict_seconds is
        from the last predict() call, in the notebooks the test set.
        """
        return {
            "model": type(self).__name__,
            "n_parameters": self.n_parameters,
            "fit_seconds": round(self.fit_seconds, 3),
            "predict_seconds": round(self.predict_seconds, 3),
            **self.fit_settings,
        }

    def save(self, path) -> None:
        """Weights, training history, time and fit settings in one file."""
        torch.save(
            {
                "state_dict": self.state_dict(),
                "history": self.history,
                "fit_settings": self.fit_settings,
                "fit_seconds": self.fit_seconds,
            },
            path,
        )

    def load(self, path) -> None:
        """Restore what save() wrote. The model stays on the CPU."""
        saved = torch.load(path, map_location=self.device)
        self.load_state_dict(saved["state_dict"])
        self.history = saved["history"]
        self.fit_settings = saved["fit_settings"]
        self.fit_seconds = saved["fit_seconds"]

    def fit_or_load(self, path, train, val, **fit_kwargs) -> list[dict]:
        """Load from path if it exists, otherwise fit and save there.

        Lets a notebook be re-run without retraining. Delete the file to
        force a retrain.

        Parameters
        ----------
        path : file to read or write, e.g. checkpoints/exp1/mlp.pt
        train, val, **fit_kwargs : passed to fit()

        Returns
        -------
        the training history, loaded or fresh
        """
        path = Path(path)
        if path.exists():
            self.load(path)
            print(f"loaded {path} ({len(self.history)} epochs)")
            return self.history
        history = self.fit(train, val, **fit_kwargs)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.save(path)
        print(f"saved {path}")
        return history


# ---- standard neural models --------------------------------------------


class MLP(ForecastModel):
    """Flatten the window, hidden layers, reshape to the horizon.

    Parameters
    ----------
    lookback, horizon, n_vars : int, from the dataset
    hidden : list[int], widths of the hidden layers
    n_inputs : int, channels of x; n_vars unless the data has extra
        channels
    """

    def __init__(
        self,
        lookback: int,
        horizon: int,
        n_vars: int,
        hidden: list[int],
        n_inputs: int | None = None,
    ):
        super().__init__()
        self.horizon, self.n_vars, self.hidden = horizon, n_vars, hidden
        n_inputs = n_inputs or n_vars
        sizes = [lookback * n_inputs] + hidden + [horizon * n_vars]
        layers = [torch.nn.Flatten()]
        for i in range(len(sizes) - 1):
            layers.append(torch.nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(torch.nn.Tanh())
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(x).view(-1, self.horizon, self.n_vars)

    def describe(self) -> dict:
        return super().describe() | {"hidden": self.hidden}


class LastTokenHead(ForecastModel):
    """A token-emitting DeepONet branch with a linear forecast head in
    place of the trunk and combine: the last token is mapped to the
    whole horizon by one linear layer. Built around the S-NOT branch it
    is the S-NOT's standard counterpart, the two sharing the branch
    class. Ignores t.

    Parameters
    ----------
    branch : nn.Module, x -> (batch, lookback, embed_dim) tokens
    embed_dim : int, token width of the branch
    horizon, n_vars : int, from the dataset
    """

    def __init__(
        self,
        branch: torch.nn.Module,
        embed_dim: int,
        horizon: int,
        n_vars: int,
    ):
        super().__init__()
        self.horizon, self.n_vars = horizon, n_vars
        self.branch = branch
        self.head = torch.nn.Linear(embed_dim, horizon * n_vars)

    def forward(self, x, t):
        tokens = self.branch(x)
        return self.head(tokens[:, -1]).view(-1, self.horizon, self.n_vars)


class Seq2Seq(ForecastModel):
    """RNN encoder-decoder with a per-step linear readout: the
    S-DeepONet branch of src.s_deeponet with the output head in place of
    the trunk, so the S-DeepONet comparison is exact. Two encoder layers
    read the window, the last state is repeated over the horizon, two
    decoder layers unroll it, and one linear layer per step gives the
    variables. Ignores t.

    Parameters
    ----------
    lookback, horizon, n_vars : int, from the dataset
    cell : str, "gru" or "lstm"
    units : tuple[int, int, int, int], widths of the two encoder and
        two decoder layers
    n_inputs : int, channels of x; n_vars unless the data has extra
        channels
    """

    def __init__(
        self,
        lookback: int,
        horizon: int,
        n_vars: int,
        cell: str = "lstm",
        units: tuple[int, int, int, int] = (64, 32, 32, 64),
        n_inputs: int | None = None,
    ):
        super().__init__()
        self.horizon, self.n_vars = horizon, n_vars
        self.cell, self.units = cell, units
        rnn = {"gru": torch.nn.GRU, "lstm": torch.nn.LSTM}[cell]
        self.encoder1 = rnn(n_inputs or n_vars, units[0], batch_first=True)
        self.encoder2 = rnn(units[0], units[1], batch_first=True)
        self.decoder1 = rnn(units[1], units[2], batch_first=True)
        self.decoder2 = rnn(units[2], units[3], batch_first=True)
        self.head = torch.nn.Linear(units[3], n_vars)

    def forward(self, x, t):
        h, _ = self.encoder1(x)
        h, _ = self.encoder2(h)
        h, _ = self.decoder1(h[:, -1:].expand(-1, self.horizon, -1))
        h, _ = self.decoder2(h)
        return self.head(h)

    def describe(self) -> dict:
        return super().describe() | {
            "cell": self.cell,
            "units": list(self.units),
        }


# ---- baselines ---------------------------------------------------------


class Baseline(ForecastModel):
    """A model with nothing to learn. fit() returns an empty history and
    fit_or_load() never touches the disk, since fitting is free.

    Parameters
    ----------
    n_vars : int or None
        Set it when x has extra channels (USHCN's flags and season),
        so values() can drop them; None uses every channel of x.
    """

    def __init__(self, n_vars: int | None = None):
        super().__init__()
        self.n_vars = n_vars

    def values(self, x: torch.Tensor) -> torch.Tensor:
        """x without the extra channels, (batch, lookback, n_vars)."""
        return x[..., : self.n_vars] if self.n_vars else x

    def fit(self, *args, **kwargs) -> list[dict]:
        return []

    def fit_or_load(self, path, train, val, **fit_kwargs) -> list[dict]:
        return self.fit(train, val, **fit_kwargs)


class LastValue(Baseline):
    """Repeat the last observed value over the whole horizon."""

    def forward(self, x, t):
        return self.values(x)[:, -1:, :].expand(-1, t.shape[1], -1)


class Mean(Baseline):
    """Predict the mean of the observed window for every step ahead."""

    def forward(self, x, t):
        return self.values(x).mean(1, keepdim=True).expand(-1, t.shape[1], -1)


class Climatology(Baseline):
    """The training mean for the target's day of the year, per
    variable: the seasonal cycle and nothing else. Needs t with the
    day of the year in [0, 1] as its second column (USHCN gives that),
    so it can be the floor for stations with no inputs of their own.

    Parameters
    ----------
    window : int, days on either side of a day of the year averaged
        together, so the table is smooth
    """

    def __init__(self, window: int = 7, n_vars: int | None = None):
        super().__init__(n_vars)
        self.window = window
        self.table: torch.Tensor | None = None  # (366, n_vars)

    def fit(self, train, val, **kwargs) -> list[dict]:
        """Average the training targets by day of the year, ignoring
        missing ones, then smooth around the year."""
        y = train.dataset.y.flatten(0, 1).numpy()
        day = np.rint(train.dataset.t[..., 1].flatten().numpy() * 366)
        day = day.astype(int) % 366
        n_vars = y.shape[1]
        total = np.zeros((366, n_vars))
        count = np.zeros((366, n_vars))
        known = ~np.isnan(y)
        np.add.at(total, day, np.where(known, y, 0.0))
        np.add.at(count, day, known)
        kernel = np.arange(-self.window, self.window + 1)
        total = sum(np.roll(total, k, axis=0) for k in kernel)
        count = sum(np.roll(count, k, axis=0) for k in kernel)
        with np.errstate(invalid="ignore"):
            table = total / count
        # a variable with no value near some day of the year falls back
        # to its mean over all days, and to zero if it has no value at all
        fallback = np.nan_to_num(np.nanmean(np.where(known, y, np.nan), 0))
        table = np.where(np.isnan(table), fallback, table)
        self.table = torch.as_tensor(table, dtype=torch.float32)
        return []

    def forward(self, x, t):
        day = torch.round(t[..., 1] * 366).long() % 366
        return self.table.to(x.device)[day]

    def describe(self) -> dict:
        return super().describe() | {"window": self.window}
