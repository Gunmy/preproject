"""Data loading for forecasting experiments.

Every dataset is reduced to one array of shape
(n_series, n_steps, n_vars). From there the base class does splitting,
scaling and windowing the same way for all datasets, and hands out
torch DataLoaders whose batches are (x, t, y):

    x: (batch, lookback, n_vars)  observed window, branch net input
    t: (batch, horizon, 1)        query times in (0, 1], trunk net input
    y: (batch, horizon, n_vars)   future values, the targets

A DeepONet uses all three. A standard model ignores t.

A dataset may leave NaN where a value is unknown (USHCN). The scaler
ignores NaN, the models' loss and the metrics skip those targets, and
the dataset is responsible for giving x no NaN.

The two datasets are Weather and USHCN. A dataset subclasses
ForecastData and implements load() and plot_raw(); plot_series() and
describe() in the base class work for every dataset.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


class ForecastData:
    """Base class for all datasets. Subclasses implement load() only.

    Parameters
    ----------
    lookback : int
        Number of past time steps the model sees.
    horizon : int
        Number of future time steps the model predicts.
    stride : int
        Step between the starts of consecutive windows. 1 uses every
        possible window, larger values give fewer, less overlapping ones.
    fractions : tuple[float, float, float]
        Train, validation and test shares. Must sum to 1.
    borders : tuple[int, int, int] or None
        Row counts of the train, validation and test parts of a single
        long series, as the long-horizon benchmarks fix them. Replaces
        fractions; the validation and test parts are prefixed by the last
        `lookback` rows of the part before them, so every row of a part
        is a target once. None splits by fractions.
    """

    def __init__(
        self,
        lookback: int,
        horizon: int,
        stride: int = 1,
        fractions: tuple[float, float, float] = (0.7, 0.1, 0.2),
        borders: tuple[int, int, int] | None = None,
    ):
        self.lookback = lookback
        self.horizon = horizon
        self.stride = stride
        self.fractions = fractions
        self.borders = borders
        self.n_vars: int | None = None  # set by loaders()
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.var_names: list[str] | None = None

    def describe(self) -> dict:
        """Everything needed to rebuild this dataset, for the run JSON.

        Returns
        -------
        dict
            Class name plus the constructor arguments. Subclasses add
            their own arguments. Values must be JSON serialisable.
        """
        out = {
            "dataset": type(self).__name__,
            "lookback": self.lookback,
            "horizon": self.horizon,
            "stride": self.stride,
        }
        if self.borders is None:
            out["fractions"] = list(self.fractions)
        else:
            out["borders"] = list(self.borders)
        return out

    # ---- implemented by each dataset -----------------------------------

    def load(self) -> np.ndarray:
        """Return the raw data.

        Returns
        -------
        np.ndarray, float32, shape (n_series, n_steps, n_vars)
            n_series is 1 for a single long recording (Weather, USHCN)
            and > 1 for data with many trajectories.
            All series must have the same length. Should also set
            self.var_names, a list of n_vars column names, if known.
        """
        raise NotImplementedError

    def plot_raw(self) -> plt.Figure:
        """Show the original data before any splitting, scaling or windowing.

        Dataset specific: a real dataset shows its file with real dates,
        a simulated one shows the system that generated it. Each subclass
        decides what "raw" means for it.

        Returns
        -------
        matplotlib.figure.Figure
        """
        raise NotImplementedError

    # ---- shared pipeline -----------------------------------------------

    def split(
        self, series: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split into train, validation and test.

        Parameters
        ----------
        series : (n_series, n_steps, n_vars)

        Returns
        -------
        train, val, test : each (n_series_part, n_steps_part, n_vars)
            One long series is split along time, so the test set is the
            last 20 % of the recording. Many series are split along the
            series axis, so test trajectories are never seen in training.
            With borders, the parts are the given row counts and the
            validation and test parts start `lookback` rows early.
        """
        if self.borders is not None:
            n_train, n_val, n_test = self.borders
            end_val = n_train + n_val
            train = series[:, :n_train]
            val = series[:, n_train - self.lookback : end_val]
            test = series[:, end_val - self.lookback : end_val + n_test]
            return train, val, test
        n_series, n_steps, _ = series.shape
        axis = 1 if n_series == 1 else 0
        n_total = series.shape[axis]
        n_train = int(n_total * self.fractions[0])
        n_val = int(n_total * self.fractions[1])
        parts = np.split(series, [n_train, n_train + n_val], axis=axis)
        return parts[0], parts[1], parts[2]

    def fit_scaler(self, train: np.ndarray) -> None:
        """Compute per-variable mean and std from the training data.

        Parameters
        ----------
        train : (n_series, n_steps, n_vars)

        Sets self.mean and self.std, each of shape (n_vars,).
        """
        flat = train.reshape(-1, train.shape[-1])
        self.mean = np.nanmean(flat, axis=0)
        self.std = np.nanstd(flat, axis=0)

    def scale(self, series: np.ndarray) -> np.ndarray:
        """Standardise with the training mean and std.

        Parameters
        ----------
        series : (..., n_vars), any leading shape

        Returns
        -------
        np.ndarray, same shape, roughly zero mean and unit variance
        """
        return (series - self.mean) / self.std

    def unscale(self, series: np.ndarray | torch.Tensor) -> np.ndarray:
        """Undo scale(), so metrics can be reported in original units.

        Parameters
        ----------
        series : (..., n_vars), numpy array or torch tensor

        Returns
        -------
        np.ndarray, same shape, original units
        """
        if isinstance(series, torch.Tensor):
            series = series.detach().cpu().numpy()
        return series * self.std + self.mean

    def windows(self, series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cut every series into (past, future) pairs with a sliding window.

        Parameters
        ----------
        series : (n_series, n_steps, n_vars)

        Returns
        -------
        x : (n_windows, lookback, n_vars)
            Past values. Window i covers steps [i, i + lookback).
        y : (n_windows, horizon, n_vars)
            Future values. Window i covers [i + lookback, i + lookback
            + horizon). Windows from all series are stacked together.
        """
        total = self.lookback + self.horizon
        starts = range(0, series.shape[1] - total + 1, self.stride)
        chunks = np.stack([series[:, i : i + total] for i in starts], axis=1)
        chunks = chunks.reshape(-1, total, series.shape[2])
        return chunks[:, : self.lookback], chunks[:, self.lookback :]

    def query_times(self) -> np.ndarray:
        """Trunk net input: where in the future each target lies.

        Returns
        -------
        np.ndarray, float32, shape (horizon, 1)
            Evenly spaced values 1/horizon, 2/horizon, ..., 1.0, so the
            last target sits at t = 1 regardless of the horizon length.
        """
        t = np.arange(1, self.horizon + 1, dtype=np.float32) / self.horizon
        return t[:, None]

    def loaders(
        self, batch_size: int
    ) -> tuple[DataLoader, DataLoader, DataLoader]:
        """Run the whole pipeline and return torch DataLoaders.

        Steps: load -> split -> fit_scaler on train -> scale all ->
        windows.

        Parameters
        ----------
        batch_size : int

        Returns
        -------
        train, val, test : DataLoader
            Each batch is a tuple (x, t, y) of float32 tensors:
            x (batch, lookback, n_vars), t (batch, horizon, 1),
            y (batch, horizon, n_vars). Only train is shuffled.
        """
        train, val, test = self.split(self.load())
        self.n_vars = train.shape[2]
        self.fit_scaler(train)
        t = self.query_times()
        out = []
        for part, shuffle in ((train, True), (val, False), (test, False)):
            x, y = self.windows(self.scale(part))
            dataset = WindowDataset(x, t, y)
            out.append(DataLoader(dataset, batch_size, shuffle=shuffle))
        return out[0], out[1], out[2]

    # ---- shared visualisation ------------------------------------------

    def plot_series(
        self,
        series: np.ndarray,
        index: int = 0,
        steps: slice = slice(None),
        title: str = "",
    ) -> plt.Figure:
        """Plot one series from an array, one subplot per variable.

        Works on anything shaped like load() output, scaled or not:
        the raw array, a split part, or unscale()d predictions.

        Parameters
        ----------
        series : (n_series, n_steps, n_vars)
        index : int
            Which series to show, along the first axis.
        steps : slice
            Which time steps to show, e.g. slice(0, 500) to zoom in.
        title : str

        Returns
        -------
        matplotlib.figure.Figure
            n_vars stacked subplots sharing the time axis. The x axis is
            the step number within the slice.
        """
        data = series[index, steps]
        n_vars = data.shape[1]
        names = self.var_names or [f"var {i}" for i in range(n_vars)]
        fig, axes = plt.subplots(
            n_vars, 1, sharex=True, figsize=(10, 1.6 * n_vars + 0.8)
        )
        axes = np.atleast_1d(axes)
        x = np.arange(data.shape[0]) + (steps.start or 0)
        for ax, name, column in zip(axes, names, data.T):
            ax.plot(x, column, linewidth=1)
            ax.set_ylabel(name)
            ax.grid(alpha=0.3)
        axes[-1].set_xlabel("step")
        fig.suptitle(title)
        fig.tight_layout()
        return fig


class WindowDataset(Dataset):
    """Holds windowed arrays and returns one (x, t, y) sample at a time.

    Parameters
    ----------
    x : (n_windows, lookback, n_inputs)
    t : (horizon, k), the same for every window, or (n_windows, horizon, k)
        when the query carries something per window (USHCN adds the
        target's day of year as a second column)
    y : (n_windows, horizon, n_vars)
    """

    def __init__(self, x: np.ndarray, t: np.ndarray, y: np.ndarray):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.t = torch.as_tensor(t, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        t = self.t[i] if self.t.ndim == 3 else self.t
        return self.x[i], t, self.y[i]


# ---- datasets ----------------------------------------------------------


class Weather(ForecastData):
    """Jena weather station, 10-minute readings of 2020, the version
    shared with the Autoformer paper.

    21 variables: pressure, temperatures, humidity, vapour pressures,
    wind, rain, radiation and CO2 (named OT, the usual target, last
    column). 52,696 rows. The default borders are the benchmark's split
    by rows: int(0.7 n) training, int(0.2 n) test, the rest validation.

    Expects the CSV at data/weather/weather.csv, from the Autoformer
    Google Drive folder.
    """

    path = DATA_DIR / "weather" / "weather.csv"

    def __init__(self, lookback: int, horizon: int, **kwargs):
        kwargs.setdefault("borders", (36887, 5270, 10539))
        super().__init__(lookback, horizon, **kwargs)

    def read(self) -> pd.DataFrame:
        """The CSV with real dates; the column names are Latin-1."""
        return pd.read_csv(
            self.path, index_col="date", parse_dates=True, encoding="latin-1"
        )

    def load(self) -> np.ndarray:
        """Read the CSV with pandas.

        Returns
        -------
        np.ndarray, float32, shape (1, 52696, 21)
        """
        df = self.read()
        self.var_names = list(df.columns)
        return df.to_numpy(dtype=np.float32)[None]

    def plot_raw(self) -> plt.Figure:
        """All 21 columns against real dates, one subplot each."""
        df = self.read()
        fig, axes = plt.subplots(
            len(df.columns), 1, sharex=True, figsize=(10, 30)
        )
        for ax, column in zip(axes, df.columns):
            ax.plot(df.index, df[column], linewidth=0.5)
            ax.set_ylabel(column, fontsize=8)
            ax.grid(alpha=0.3)
        axes[-1].set_xlabel("date")
        fig.suptitle("Weather raw, 10 minutes, 2020")
        fig.tight_layout()
        return fig


# ---- USHCN daily weather ------------------------------------------------

USHCN_DIR = DATA_DIR / "ushcn"
ELEMENTS = ["prcp", "snow", "snwd", "tmax", "tmin"]
# quality flags whose values are dropped: 3 invalid, T and U failed a
# consistency check, N substituted from the three nearest stations (that
# is spatial interpolation already done by NOAA, which would leak into
# the ground truth). R, "precipitation not reported, 0 inserted", is kept
# as the zero it is; the edit flags A, B, S, ... are corrected values.
BAD_FLAGS = set("3TUN")
# measurement flag S: the day's amount was lumped into a later
# accumulated total and the day recorded as 0, so the 0 is not a value
LUMPED = "S"


def distances_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Great-circle distances between two sets of points.

    a (n, 2) and b (m, 2) hold latitude and longitude in degrees; the
    result is (n, m) in kilometres, elevation ignored."""
    lat_a, lon_a = np.radians(a[:, None, 0]), np.radians(a[:, None, 1])
    lat_b, lon_b = np.radians(b[None, :, 0]), np.radians(b[None, :, 1])
    h = (
        np.sin((lat_b - lat_a) / 2) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin((lon_b - lon_a) / 2) ** 2
    )
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


@dataclass(frozen=True)
class HiddenStations:
    """Hide whole stations, to test forecasts at unseen locations.

    The `n` hidden stations are the ones farthest apart: the first is
    drawn from `seed`, every next one is the station farthest from all
    those already chosen. They leave x, y and the station table; their
    true values stay available through USHCN.hidden_targets().

    Parameters
    ----------
    n : int, stations to hide
    seed : int, picks the first station
    """

    n: int
    seed: int = 0

    def hidden(self, latlon: np.ndarray, box: tuple) -> np.ndarray:
        """latlon (n_stations, 2) in degrees -> (n_stations,) bool. The
        box is not used; HiddenSquare, which takes the same arguments,
        needs it."""
        distance = distances_km(latlon, latlon)
        rng = np.random.default_rng(self.seed)
        chosen = [int(rng.integers(len(latlon)))]
        while len(chosen) < self.n:
            to_nearest_chosen = distance[:, chosen].min(axis=1)
            chosen.append(int(to_nearest_chosen.argmax()))
        hidden = np.zeros(len(latlon), dtype=bool)
        hidden[chosen] = True
        return hidden


@dataclass(frozen=True)
class HiddenSquare:
    """Hide the stations inside one square of the region, to test
    forecasts where no kept station is near. Takes the place of
    HiddenStations.

    The square grows from a fixed place until it holds `n` stations:
    from the north-east corner of the box ("corner") or from its centre
    ("middle"). Its sides are in degrees, like the box. Nothing is
    random, so the hidden stations are the same on every run.

    Parameters
    ----------
    n : int, stations to hide
    where : str, "corner" or "middle"
    """

    n: int
    where: str = "corner"

    def reach(self, latlon: np.ndarray, box: tuple) -> np.ndarray:
        """How far the square has to reach before it holds each
        station, in degrees: from the corner, or from the centre (half
        the side). latlon (n_stations, 2) -> (n_stations,)."""
        south, north, west, east = box
        lat, lon = latlon[:, 0], latlon[:, 1]
        if self.where == "corner":
            return np.maximum(north - lat, east - lon)
        return np.maximum(
            np.abs(lat - (south + north) / 2), np.abs(lon - (west + east) / 2)
        )

    def hidden(self, latlon: np.ndarray, box: tuple) -> np.ndarray:
        """latlon (n_stations, 2) in degrees -> (n_stations,) bool: the
        n stations the growing square reaches first."""
        hidden = np.zeros(len(latlon), dtype=bool)
        hidden[np.argsort(self.reach(latlon, box))[: self.n]] = True
        return hidden

    def square(
        self, latlon: np.ndarray, box: tuple
    ) -> tuple[float, float, float, float]:
        """The square as (south, north, west, east), just wide enough
        for its n stations. latlon holds every station of the box, kept
        and hidden."""
        south, north, west, east = box
        reach = float(np.sort(self.reach(latlon, box))[self.n - 1])
        if self.where == "corner":
            return (north - reach, north, east - reach, east)
        lat, lon = (south + north) / 2, (west + east) / 2
        return (lat - reach, lat + reach, lon - reach, lon + reach)


def read_ushcn_stations() -> pd.DataFrame:
    """The USHCN v2.5 station list: id (six digits), lat, lon, elev (m)."""
    stations = pd.read_fwf(
        USHCN_DIR / "raw" / "ushcn-v2.5-stations.txt",
        colspecs=[(5, 11), (12, 20), (21, 30), (31, 37), (38, 40), (41, 71)],
        names=["id", "lat", "lon", "elev", "state", "name"],
        dtype={"id": str},
    )
    return stations.set_index("id")


def complete_stations(first: int, last: int) -> list[str]:
    """Station IDs with at least one value in every year from first to
    last, from all 48 state files. Scanned once and cached as
    data/ushcn/complete_<first>_<last>.txt, one ID per line."""
    cache = USHCN_DIR / f"complete_{first}_{last}.txt"
    if cache.exists():
        return cache.read_text().split()
    years: dict[str, set[int]] = {}
    for path in sorted((USHCN_DIR / "raw").glob("state??")):
        with open(path) as lines:
            for line in lines:
                year = int(line[13:17])
                if not first <= year <= last:
                    continue
                days = int(line[20:22])
                slots = (line[24 + 8 * d : 28 + 8 * d] for d in range(days))
                if any(v != "-999" for v in slots):
                    station = line[0:6].replace(" ", "0")
                    years.setdefault(station, set()).add(year)
    n_years = last - first + 1
    complete = sorted(s for s, y in years.items() if len(y) == n_years)
    cache.write_text("\n".join(complete))
    return complete


def densest_box(
    stations: pd.DataFrame, size: float, step: float = 0.5
) -> tuple[float, float, float, float]:
    """The size x size degree window holding the most of the given
    stations, as (south, north, west, east). Corners are searched on a
    grid of `step` degrees over the stations' extent; edges count as
    inside, like the box filter in USHCN. Ties go to the southernmost,
    then westernmost window."""
    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    souths = np.arange(np.floor(lat.min()), np.ceil(lat.max()) - size, step)
    wests = np.arange(np.floor(lon.min()), np.ceil(lon.max()) - size, step)
    best, most = None, -1
    for south in souths:
        in_lat = (lat >= south) & (lat <= south + size)
        for west in wests:
            inside = in_lat & (lon >= west) & (lon <= west + size)
            if inside.sum() > most:
                best, most = (south, west), inside.sum()
    south, west = best
    return (
        float(south),
        float(south + size),
        float(west),
        float(west + size),
    )


def read_ushcn_daily(
    ids: list[str], first: pd.Timestamp, last: pd.Timestamp
) -> np.ndarray:
    """Daily values of the five elements for the given stations.

    Reads the fixed-width state files in data/ushcn/raw (format in the
    README there: one record per station, element, year and month with
    31 slots of flag, value, flag, flag). Values are converted to mm and
    degrees Celsius; -999, the BAD_FLAGS and the LUMPED days become NaN.

    Returns
    -------
    np.ndarray, float32, (n_days, n_stations, 5), NaN where no value
    """
    n_days = (last - first).days + 1
    values = np.full((n_days, len(ids), len(ELEMENTS)), np.nan, np.float32)
    column = {station: i for i, station in enumerate(ids)}
    scale = {"PRCP": 0.254, "SNOW": 2.54, "SNWD": 25.4}  # to mm
    for state in sorted({station[:2] for station in ids}):
        with open(USHCN_DIR / "raw" / f"state{state}") as lines:
            for line in lines:
                station = line[0:6].replace(" ", "0")
                year = int(line[13:17])
                if (
                    station not in column
                    or not first.year <= year <= last.year
                ):
                    continue
                element = line[7:11]
                month, days = int(line[17:19]), int(line[20:22])
                day0 = (pd.Timestamp(year, month, 1) - first).days
                for d in range(days):
                    value = int(line[24 + 8 * d : 28 + 8 * d])
                    quality, measured = line[29 + 8 * d], line[28 + 8 * d]
                    if value == -999 or quality in BAD_FLAGS:
                        continue
                    if measured == LUMPED:
                        continue
                    if element in scale:
                        value = value * scale[element]
                    else:
                        value = (value - 32) * 5 / 9
                    k = ELEMENTS.index(element.lower())
                    values[day0 + d, column[station], k] = value
    return values


class USHCN(ForecastData):
    """Daily weather from the USHCN station network, one region as one
    series.

    Five elements per station and day: precipitation, snowfall, snow
    depth (mm), maximum and minimum temperature (degrees Celsius). The
    stations inside `box` with data in every year of `years` are kept,
    in the order of the station list. Without a `box`, the region is the
    `size` x `size` degree window holding the most stations with data
    in every year (`densest_box`), so the only choice is how large an
    area the branch sees. An element is "reported" by a
    station when it has a value on at least `threshold` of the days;
    its holes are filled from the past only, so that no input uses a
    later day (temperatures and snow depth carried forward,
    precipitation and snowfall by zero).
    Below the threshold the element is unreported: its values stay NaN
    where there is none and are kept where there is one, as partial
    ground truth. load() returns (1, n_days, n_stations * 5), columns
    station-major, element within station.

    x carries every station's five elements, zero where not observed,
    followed by one observed flag per station and element, so
    n_inputs = 2 * n_vars; with `season` two more channels follow, the
    sine and cosine of each input day's day of the year. y holds
    measured values only: NaN where there is no value and where a hole
    was filled, so a filled value is an input but never a target. t has
    two columns: k / horizon as
    everywhere, and the target's day of the year in [0, 1] for the
    climatology baseline and the station trunk. Scaling is per element,
    shared by all stations.

    Parameters
    ----------
    lookback, horizon : int, days
    years : (first, last), inclusive
    split : (first validation year, first test year). The default
        gives 15 training, 3 validation and 3 test years, 71 / 14 / 14 %
    box : (south, north, west, east) in degrees, or None to search
    size : float, side of the square searched when box is None
    threshold : float, coverage a reported element needs
    season : bool, add the input days' season as two channels of x
    hidden : HiddenStations, HiddenSquare or None, whole stations to
        leave out; then
        everything above covers the kept stations only, and the hidden
        ones are reached through hidden_stations, hidden_coords and
        hidden_targets()
    """

    def __init__(
        self,
        lookback: int,
        horizon: int,
        years: tuple[int, int] = (1980, 2000),
        split: tuple[int, int] = (1995, 1998),
        box: tuple[float, float, float, float] | None = None,
        size: float = 8.5,
        threshold: float = 0.95,
        season: bool = False,
        hidden: HiddenStations | HiddenSquare | None = None,
        **kwargs,
    ):
        super().__init__(lookback, horizon, **kwargs)
        self.hidden = hidden
        self.hidden_stations: pd.DataFrame | None = None
        self.hidden_values: np.ndarray | None = None  # (n_days, n_hidden*5)
        # the values load() filled in, of the kept and the hidden stations
        self.filled: np.ndarray | None = None  # (n_days, n_vars) bool
        self.hidden_filled: np.ndarray | None = None
        self.years, self.split_years = years, split
        self.box, self.threshold = box, threshold
        self.size, self.season = size, season
        self.dates = pd.date_range(
            f"{years[0]}-01-01", f"{years[1]}-12-31", freq="D"
        )
        self.stations: pd.DataFrame | None = None
        self.reported: np.ndarray | None = None  # (n_stations, 5) bool
        self.observed: np.ndarray | None = None  # elements given in x

    def describe(self) -> dict:
        counts = self.stations["n_reported"].value_counts().sort_index()
        out = super().describe() | {
            "years": list(self.years),
            "split": list(self.split_years),
            "box": list(self.box),
            "size": self.size,
            "threshold": self.threshold,
            "n_stations": len(self.stations),
            "stations_by_reported": {
                int(k): int(v) for k, v in counts.items()
            },
            "season": self.season,
        }
        # The split is by year ("split"), so fractions would mislead.
        out.pop("fractions", None)
        if self.hidden is not None:
            out["hidden"] = asdict(self.hidden) | {
                "ids": list(self.hidden_stations["id"])
            }
        return out

    @property
    def n_inputs(self) -> int:
        # self.season is a switch
        return 2 * self.n_vars + 2 * self.season

    @property
    def n_stations(self) -> int:
        return len(self.stations)

    @property
    def coords(self) -> np.ndarray:
        """(n_stations, 3): latitude, longitude and elevation, each
        scaled to [0, 1] within the box, for a station trunk."""
        st = self.stations
        return self.scale_coords(st["lat"], st["lon"], st["elev"])

    @property
    def hidden_coords(self) -> np.ndarray:
        """(n_hidden, 3): the hidden stations' coordinates, scaled as
        coords is."""
        st = self.hidden_stations
        return self.scale_coords(st["lat"], st["lon"], st["elev"])

    def scale_coords(self, lat, lon, elev) -> np.ndarray:
        """Any points' latitude, longitude (degrees) and elevation (m),
        each (n,), as the (n, 3) trunk coordinates: latitude and
        longitude scaled to [0, 1] within the box, elevation by the
        range of the stations."""
        south, north, west, east = self.box
        low, high = self.stations["elev"].min(), self.stations["elev"].max()
        scaled = [
            (np.asarray(lat) - south) / (north - south),
            (np.asarray(lon) - west) / (east - west),
            (np.asarray(elev) - low) / (high - low),
        ]
        return np.stack(scaled, 1).astype(np.float32)

    def raw(self) -> tuple[np.ndarray, pd.DataFrame]:
        """Daily values of every station in the box, before the
        threshold: (n_days, n_stations, 5) with NaN, and the station
        table. Parsed once and cached in data/ushcn/. Resolves the box
        first when none was given."""
        if self.box is None:
            stations = read_ushcn_stations()
            complete = complete_stations(*self.years)
            self.box = densest_box(
                stations[stations.index.isin(complete)], self.size
            )
        south, north, west, east = self.box
        tag = "_".join(str(v) for v in (*self.box, *self.years))
        cache = USHCN_DIR / f"box_{tag}.npz"
        columns = ["id", "lat", "lon", "elev", "name"]
        if cache.exists():
            saved = np.load(cache)
            stations = pd.DataFrame({c: saved[c] for c in columns})
            return saved["values"], stations
        stations = read_ushcn_stations()
        inside = stations[
            stations["lat"].between(south, north)
            & stations["lon"].between(west, east)
        ]
        values = read_ushcn_daily(
            list(inside.index), self.dates[0], self.dates[-1]
        )
        # keep stations with data in every year
        has_value = ~np.isnan(values).all(axis=2)  # (n_days, n_stations)
        per_year = (
            pd.DataFrame(has_value, index=self.dates)
            .groupby(self.dates.year)
            .any()
        )
        active = per_year.all(axis=0).to_numpy()
        values, inside = values[:, active], inside[active]
        stations = inside[["lat", "lon", "elev", "name"]].reset_index()
        np.savez(
            cache,
            values=values,
            **{c: stations[c].to_numpy().astype(str) for c in ("id", "name")},
            **{c: stations[c].to_numpy() for c in ("lat", "lon", "elev")},
        )
        return values, stations

    def load(self) -> np.ndarray:
        values, stations = self.raw()
        n_days, n_stations, _ = values.shape
        coverage = 1 - np.isnan(values).mean(axis=0)  # (n_stations, 5)
        self.reported = coverage >= self.threshold
        missing = np.isnan(values)  # before the holes are filled
        for i in range(n_stations):
            frame = pd.DataFrame(values[:, i], columns=ELEMENTS)
            for k, element in enumerate(ELEMENTS):
                if not self.reported[i, k]:
                    continue
                if element in ("tmax", "tmin"):
                    # the last measured value; a hole before the first
                    # value of the series takes that first value
                    filled = frame[element].ffill().bfill()
                elif element == "snwd":
                    filled = frame[element].ffill().fillna(0.0)
                else:
                    filled = frame[element].fillna(0.0)
                values[:, i, k] = filled.to_numpy()
        filled = missing & ~np.isnan(values)
        stations["n_reported"] = self.reported.sum(axis=1)
        if self.hidden is not None:
            hide = self.hidden.hidden(
                stations[["lat", "lon"]].to_numpy(), self.box
            )
            self.hidden_stations = stations[hide].reset_index(drop=True)
            self.hidden_values = values[:, hide].reshape(n_days, -1)
            self.hidden_filled = filled[:, hide].reshape(n_days, -1)
            values, filled = values[:, ~hide], filled[:, ~hide]
            self.reported = self.reported[~hide]
            stations = stations[~hide].reset_index(drop=True)
            n_stations = len(stations)
        self.filled = filled.reshape(n_days, -1)
        self.observed = self.reported.copy()
        self.stations = stations
        self.var_names = [
            f"{station}:{element}"
            for station in stations["id"]
            for element in ELEMENTS
        ]
        return values.reshape(1, n_days, n_stations * len(ELEMENTS))

    def plot_raw(self) -> plt.Figure:
        values = self.load()[0].reshape(len(self.dates), -1, len(ELEMENTS))
        st = self.stations
        fig = plt.figure(figsize=(17, 8))
        grid = fig.add_gridspec(len(ELEMENTS), 3, width_ratios=[1.1, 1, 1])
        ax = fig.add_subplot(grid[:, 0])
        colors = {
            5: "#0d366b",
            4: "#256abf",
            3: "#5598e7",
            2: "#9ec5f4",
            1: "#cde2fb",
        }
        for n, color in colors.items():
            part = st[st["n_reported"] == n]
            ax.scatter(
                part["lon"],
                part["lat"],
                s=30,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                label=f"{n} of 5 reported ({len(part)})",
            )
        none = st[st["n_reported"] == 0]
        ax.scatter(
            none["lon"],
            none["lat"],
            s=36,
            facecolor="white",
            edgecolor="gray",
            linewidth=1.2,
            label=f"none, query only ({len(none)})",
        )
        ax.set_aspect(1 / np.cos(np.radians(np.mean(self.box[:2]))))
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_title(f"{len(st)} stations, {self.years[0]} to {self.years[1]}")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
        shown = {
            "all five": int(np.flatnonzero(st["n_reported"] == 5)[0]),
            "four": int(np.flatnonzero(st["n_reported"] == 4)[0]),
        }
        for col, (label, i) in enumerate(shown.items(), start=1):
            for k, element in enumerate(ELEMENTS):
                ax = fig.add_subplot(grid[k, col])
                ax.plot(self.dates, values[:, i, k], lw=0.5)
                ax.set_ylabel(element)
                if k == 0:
                    ax.set_title(f"station {st['id'][i]}, {label} reported")
                if k < len(ELEMENTS) - 1:
                    ax.set_xticklabels([])
        fig.tight_layout()
        return fig

    def plot_map(self) -> plt.Figure:
        """Every USHCN station, with the chosen box drawn on top. One
        degree is equally wide on both axes, so the box is a square."""
        _, inside = self.raw()
        stations = read_ushcn_stations()
        complete = stations.index.isin(complete_stations(*self.years))
        south, north, west, east = self.box
        fig, ax = plt.subplots(figsize=(13, 6.5))
        ax.scatter(
            stations["lon"][~complete],
            stations["lat"][~complete],
            s=8,
            color="lightgray",
            label=f"not in every year ({(~complete).sum()})",
        )
        ax.scatter(
            stations["lon"][complete],
            stations["lat"][complete],
            s=8,
            color="#256abf",
            label=f"data in every year ({complete.sum()})",
        )
        ax.add_patch(
            plt.Rectangle(
                (west, south),
                east - west,
                north - south,
                fill=False,
                edgecolor="crimson",
                linewidth=2,
                label=f"chosen box ({len(inside)} stations)",
            )
        )
        ax.set_aspect("equal")
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_title(
            f"{len(stations)} USHCN stations, "
            f"{self.years[0]} to {self.years[1]}"
        )
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig

    def plot_hidden(self) -> plt.Figure:
        """The box with the kept stations as circles and the hidden ones
        as crosses. Call after load()."""
        kept, hidden = self.stations, self.hidden_stations
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(
            kept["lon"],
            kept["lat"],
            s=45,
            facecolor="none",
            edgecolor="#256abf",
            linewidth=1.5,
            label=f"kept, used for training ({len(kept)})",
        )
        ax.scatter(
            hidden["lon"],
            hidden["lat"],
            s=70,
            marker="x",
            color="crimson",
            linewidth=2,
            label=f"hidden, unseen ({len(hidden)})",
        )
        ax.set_aspect("equal")
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_title("Kept and hidden stations")
        ax.legend(
            fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2
        )
        ax.grid(alpha=0.3)
        return fig

    def hidden_targets(self, part: str) -> np.ndarray:
        """The true values at the hidden stations for every window of
        "train", "val" or "test": (n_windows, horizon, n_hidden * 5),
        scaled like y, NaN where there is no value or the value was
        filled in. Call after loaders()."""
        names = ("train", "val", "test")
        parts = dict(zip(names, self.split(self.hidden_values[None])))
        filled = dict(zip(names, self.split(self.hidden_filled[None])))
        n_hidden = len(self.hidden_stations)
        mean = np.tile(self.mean[: len(ELEMENTS)], n_hidden)
        std = np.tile(self.std[: len(ELEMENTS)], n_hidden)
        scaled = ((parts[part] - mean) / std).astype(np.float32)
        y = ForecastData.windows(self, scaled)[1]
        return self.measured_only(y, filled[part])

    def measured_only(self, y: np.ndarray, filled: np.ndarray) -> np.ndarray:
        """The targets with NaN where the value was filled in by load(),
        so that only measured values are scored and trained on.
        y (n_windows, horizon, n) of one split part, filled (1, n_days,
        n) bool of the same part."""
        mask = ForecastData.windows(self, filled.astype(np.float32))[1] > 0
        return np.where(mask, np.nan, y).astype(np.float32)

    def split(self, series: np.ndarray):
        """By year: training up to the first validation year, then
        validation, then test. Validation and test are prefixed with
        the last `lookback` days of the part before them so that their
        windows exist."""
        val_start = self.dates.get_loc(pd.Timestamp(self.split_years[0], 1, 1))
        test_start = self.dates.get_loc(
            pd.Timestamp(self.split_years[1], 1, 1)
        )
        return (
            series[:, :val_start],
            series[:, val_start - self.lookback : test_start],
            series[:, test_start - self.lookback :],
        )

    def fit_scaler(self, train: np.ndarray) -> None:
        """One mean and std per element, shared by all stations."""
        per_element = train.reshape(-1, len(ELEMENTS))
        mean = np.nanmean(per_element, axis=0)
        std = np.nanstd(per_element, axis=0)
        self.mean = np.tile(mean, self.n_stations).astype(np.float32)
        self.std = np.tile(std, self.n_stations).astype(np.float32)

    def windows(self, series: np.ndarray):
        """The base windows, then x gets its unobserved columns zeroed
        and the observed flags appended."""
        x, y = super().windows(series)
        observed = self.observed.reshape(-1)
        x = np.where(observed, x, 0.0).astype(np.float32)
        flags = np.broadcast_to(observed.astype(np.float32), x.shape)
        return np.concatenate([x, flags], axis=-1), y

    def window_dates(self, part: str) -> pd.DatetimeIndex:
        """The dates of the days in a split part, in window order."""
        val_start = self.dates.get_loc(pd.Timestamp(self.split_years[0], 1, 1))
        test_start = self.dates.get_loc(
            pd.Timestamp(self.split_years[1], 1, 1)
        )
        starts = {
            "train": (0, val_start),
            "val": (val_start - self.lookback, test_start),
            "test": (test_start - self.lookback, len(self.dates)),
        }
        first, last = starts[part]
        return self.dates[first:last]

    def window_starts(self, dates: pd.DatetimeIndex) -> range:
        """The first day of every window over a part's dates."""
        total = self.lookback + self.horizon
        return range(0, len(dates) - total + 1, self.stride)

    def query_times_per_window(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """(n_windows, horizon, 2): k / horizon and the target's day of
        the year in [0, 1]."""
        doy = dates.dayofyear.to_numpy() / 366
        targets = np.stack(
            [
                doy[i + self.lookback : i + self.lookback + self.horizon]
                for i in self.window_starts(dates)
            ]
        )
        t = np.broadcast_to(self.query_times().T, targets.shape)
        return np.stack([t, targets], axis=-1).astype(np.float32)

    def season_channels(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """(n_windows, lookback, 2): sine and cosine of each input day's
        day of the year, the season as a point on a circle."""
        angle = 2 * np.pi * dates.dayofyear.to_numpy() / 366
        circle = np.stack([np.sin(angle), np.cos(angle)], axis=-1)
        return np.stack(
            [circle[i : i + self.lookback] for i in self.window_starts(dates)]
        ).astype(np.float32)

    def loaders(self, batch_size: int):
        train, val, test = self.split(self.load())
        filled = self.split(self.filled[None])
        self.n_vars = train.shape[2]
        self.fit_scaler(train)
        out = []
        for part, was_filled, name, shuffle in (
            (train, filled[0], "train", True),
            (val, filled[1], "val", False),
            (test, filled[2], "test", False),
        ):
            x, y = self.windows(self.scale(part))
            y = self.measured_only(y, was_filled)
            dates = self.window_dates(name)
            if self.season:
                x = np.concatenate([x, self.season_channels(dates)], -1)
            t = self.query_times_per_window(dates)
            dataset = WindowDataset(x, t, y)
            out.append(DataLoader(dataset, batch_size, shuffle=shuffle))
        return out[0], out[1], out[2]
