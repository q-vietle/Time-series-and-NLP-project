"""Figures saved to disk (headless backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_series(ts: pd.DataFrame, targets: list[str], path: Path):
    n = len(targets) + 1
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.2 * n), sharex=True)
    for ax, col in zip(axes, targets):
        ax.plot(ts.index, ts[col], lw=1, label="period mean")
        ax.plot(ts.index, ts[col].rolling(7, center=True).mean(), lw=2, label="7-period MA")
        ax.set_ylabel(col)
    axes[0].legend(loc="upper right")
    axes[-1].bar(ts.index, ts["n_tweets"], color="grey")
    axes[-1].set_ylabel("n_tweets")
    _save(fig, path)


def plot_decomposition(y: pd.Series, period: int, path: Path):
    fig = STL(y, period=period, robust=True).fit().plot()
    fig.set_size_inches(12, 8)
    _save(fig, path)


def plot_acf_pacf(y: pd.Series, path: Path, lags: int = 30):
    lags = min(lags, len(y) // 2 - 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(y, ax=a1, lags=lags)
    plot_pacf(y, ax=a2, lags=lags, method="ywm")
    _save(fig, path)


def plot_forecasts(train: pd.Series, test: pd.Series, forecasts: dict[str, pd.DataFrame], path: Path):
    fig, ax = plt.subplots(figsize=(12, 5))
    context = train.iloc[-max(60, 3 * len(test)):]
    ax.plot(context.index, context, color="black", lw=1, label="train (recent context)")
    ax.plot(test.index, test, color="black", lw=2, ls="--", label="actual (hold-out)")
    for name, fc in forecasts.items():
        (line,) = ax.plot(fc.index, fc["mean"], lw=2, label=name)
        ax.fill_between(fc.index, fc["lower"], fc["upper"], color=line.get_color(), alpha=0.12)
    ax.set_ylabel(train.name)
    ax.legend()
    _save(fig, path)
