"""Forecast error metrics and a function that applies them to a model.

Metrics are numpy, run on detached CPU arrays, and are for reporting.
Training losses are torch's own (torch.nn.MSELoss etc.) and live in the
training loop, not here.

save_run() writes a run's description and results to experiments/.
plot_forecasts() compares several models on one window.
sample_forecasts() keeps a few windows with every model's forecast for
the website.
"""

import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import PROJECT_ROOT
from src.models import ForecastModel

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


class Metric:
    """A forecasting error. Subclasses set name and implement compute().

    All methods take predictions and targets of shape
    (n_windows, horizon, n_vars) in the same units. NaN in the targets
    marks a value that does not exist (USHCN) and is left out of the
    means.
    """

    name: str

    def compute(
        self, pred: np.ndarray, true: np.ndarray, axis: tuple[int, ...]
    ) -> np.ndarray:
        """Error reduced over the given axes.

        Parameters
        ----------
        pred, true : (n_windows, horizon, n_vars)
        axis : tuple of ints
            Axes to reduce over. The metric owns its reduction, so RMSE
            can take the root after the mean rather than before.

        Returns
        -------
        np.ndarray with the reduced axes removed
        """
        raise NotImplementedError

    def overall(self, pred: np.ndarray, true: np.ndarray) -> float:
        """One number over everything."""
        return float(self.compute(pred, true, axis=(0, 1, 2)))

    def per_horizon(self, pred: np.ndarray, true: np.ndarray) -> np.ndarray:
        """Error as a function of lead time, shape (horizon,)."""
        return self.compute(pred, true, axis=(0, 2))

    def per_variable(self, pred: np.ndarray, true: np.ndarray) -> np.ndarray:
        """Error for each variable, shape (n_vars,)."""
        return self.compute(pred, true, axis=(0, 1))


class MSE(Metric):
    name = "mse"

    def compute(self, pred, true, axis):
        return np.nanmean((pred - true) ** 2, axis=axis)


class MAE(Metric):
    name = "mae"

    def compute(self, pred, true, axis):
        return np.nanmean(np.abs(pred - true), axis=axis)


def evaluate(
    model: ForecastModel,
    loader: DataLoader,
    metrics: list[Metric],
    unscale: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict:
    """Predict with the model and score it with every metric.

    Parameters
    ----------
    model : ForecastModel
    loader : DataLoader of (x, t, y) from src.data; its dataset holds y
    metrics : list of Metric instances, e.g. [MSE(), MAE()]
    unscale : optional, usually data.unscale
        Applied to predictions and targets first, so metrics come out
        in original units. Without it they are in scaled units, which is
        what the benchmark papers report.

    Returns
    -------
    dict ready for json.dump:
        {metric.name: {"overall": float,
                       "per_horizon": [float, ...],
                       "per_variable": [float, ...]}}
    """
    pred = model.predict(loader)
    true = loader.dataset.y.numpy()
    if unscale is not None:
        pred, true = unscale(pred), unscale(true)
    return {
        m.name: {
            "overall": m.overall(pred, true),
            "per_horizon": m.per_horizon(pred, true).tolist(),
            "per_variable": m.per_variable(pred, true).tolist(),
        }
        for m in metrics
    }


def save_run(name: str, **parts) -> Path:
    """Write one JSON file describing a run to experiments/.

    Parameters
    ----------
    name : str
        Short experiment name, used in the file name.
    **parts : anything JSON serialisable
        Typically data=data.describe(), model=model.describe(),
        history=history, scaled=evaluate(...), original=evaluate(...).

    Returns
    -------
    Path of the written file, experiments/<name>_<timestamp>.json
    """
    now = datetime.now()
    path = EXPERIMENTS_DIR / f"{name}_{now:%Y%m%d_%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    run = {"name": name, "time": now.isoformat(timespec="seconds"), **parts}
    # compact: with indent every number gets its own line, and the
    # runs hold millions of numbers. NaN (a missing target) is
    # written as null, since JSON has no NaN and the website would choke.
    path.write_text(json.dumps(without_nan(run), separators=(",", ":")))
    return path


def without_nan(obj):
    """The same nested dicts and lists with every float NaN as None."""
    if isinstance(obj, dict):
        return {k: without_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [without_nan(v) for v in obj]
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


def sample_forecasts(
    models: dict[str, ForecastModel],
    loader: DataLoader,
    indices: list[int],
    unscale: Callable[[np.ndarray], np.ndarray],
) -> list[dict]:
    """A few windows with every model's forecast of them, in original
    units, for the website. Each forecast is timed on its own.

    Parameters
    ----------
    models : {name: fitted model}
    loader : DataLoader whose dataset holds the windows
    indices : which windows of that dataset
    unscale : data.unscale

    Returns
    -------
    list of dicts ready for json.dump, one per index:
        {"index": int,
         "x": observed window, (lookback, n_vars) nested lists,
         "y": true future, (horizon, n_vars),
         "predictions": {name: {"y": (horizon, n_vars),
                                "seconds": time of this one forecast}}}
    """
    samples = []
    for index in indices:
        x, t, y = loader.dataset[index]
        predictions = {}
        for name, model in models.items():
            model.eval()
            start = time.perf_counter()
            with torch.no_grad():
                pred = model(
                    x[None].to(model.device), t[None].to(model.device)
                )
            pred = unscale(pred[0])
            seconds = time.perf_counter() - start
            predictions[name] = {
                "y": pred.tolist(),
                "seconds": round(seconds, 6),
            }
        samples.append(
            {
                "index": index,
                "x": unscale(x).tolist(),
                "y": unscale(y).tolist(),
                "predictions": predictions,
            }
        )
    return samples


def plot_forecasts(
    preds: dict[str, np.ndarray],
    loader: DataLoader,
    index: int = 0,
    var: int = 0,
    unscale: Callable[[np.ndarray], np.ndarray] | None = None,
) -> plt.Figure:
    """One test window: the observed past, the true future and every
    model's forecast of it, for one variable.

    Parameters
    ----------
    preds : {model name: predictions (n_windows, horizon, n_vars)}
        As returned by model.predict(loader) for each model.
    loader : the loader those predictions were made on
    index : which window to show
    var : which variable to show
    unscale : optional data.unscale, to plot in original units

    Returns
    -------
    matplotlib.figure.Figure
    """
    x = loader.dataset.x[index].numpy()
    y = loader.dataset.y[index].numpy()
    if unscale is not None:
        x, y = unscale(x), unscale(y)
    past = np.arange(len(x)) - len(x)
    future = np.arange(len(y))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(past, x[:, var], color="black", linewidth=1, label="observed")
    ax.plot(future, y[:, var], color="black", linewidth=2, label="true")
    for name, pred in preds.items():
        p = pred[index, :, var]
        if unscale is not None:
            p = unscale(pred[index])[:, var]
        ax.plot(future, p, linewidth=1.2, label=name)
    ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("steps relative to forecast start")
    ax.set_title(f"window {index}, variable {var}")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
