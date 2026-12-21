"""Point and interval forecast metrics."""
from __future__ import annotations

import numpy as np


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mase(y, yhat, y_train, m: int = 1) -> float:
    """MAE scaled by in-sample (seasonal) naive MAE.

    A value below one beats the training scale, not necessarily the test baseline.
    """
    y_train = np.asarray(y_train)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return float(mae(y, yhat) / scale) if scale > 0 else float("nan")


def coverage(y, lower, upper) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))


def evaluate(y, fc, y_train, m: int = 1, observed=None) -> dict:
    """Score a forecast. `observed` (bool mask over y) restricts scoring to real
    data points: interpolated values are not ground truth."""
    if observed is not None:
        observed = np.asarray(observed, dtype=bool)
        y, fc = np.asarray(y)[observed], fc[observed]
    if len(y) == 0:
        return {"mae": np.nan, "rmse": np.nan, "mase": np.nan, "coverage_95": np.nan, "n_scored": 0}
    return {
        "n_scored": int(len(y)),
        "mae": mae(y, fc["mean"]),
        "rmse": rmse(y, fc["mean"]),
        "mase": mase(y, fc["mean"], y_train, m),
        "coverage_95": coverage(y, fc["lower"], fc["upper"]),
    }
