"""Rolling-origin (expanding window) evaluation."""
from __future__ import annotations

from typing import Callable

import pandas as pd

from .metrics import evaluate
from .models import Forecaster


def prepare_training(y: pd.Series) -> pd.Series:
    """Interpolate only within this training window; never use future targets."""
    if y.notna().sum() < 3:
        raise ValueError("Training window needs at least three observed periods")
    return y.interpolate(method="time").ffill().bfill()


def rolling_origin(y: pd.Series, make_model: Callable[[], Forecaster], n_folds: int,
                   horizon: int, step: int, m: int = 1, observed: pd.Series | None = None) -> pd.DataFrame:
    """Refit on an expanding window and score the next `horizon` points.

    Folds are anchored at the end of the series: the last fold ends at y[-1].
    """
    rows = []
    for k in range(n_folds):
        cutoff = len(y) - horizon - (n_folds - 1 - k) * step
        if cutoff < 3 * horizon:
            continue
        train, test = y.iloc[:cutoff], y.iloc[cutoff:cutoff + horizon]
        train = prepare_training(train)
        model = make_model().fit(train)
        fc = model.predict(len(test))
        mask = test.notna().to_numpy()
        if observed is not None:
            mask = mask & observed.iloc[cutoff:cutoff + horizon].to_numpy(dtype=bool)
        rows.append({"fold": k, "cutoff": train.index[-1],
                     "selected_order": str(getattr(model, "order", "")),
                     **evaluate(test, fc, train, m, mask)})
    return pd.DataFrame(rows, columns=["fold", "cutoff", "selected_order", "n_scored", "mae", "rmse", "mase", "coverage_95"])
