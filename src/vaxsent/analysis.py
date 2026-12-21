"""Explanatory time-series analysis of sentiment series.

* Change-point detection (PELT) - where does sentiment shift, without
  pre-specifying events.
* Interrupted time series (ITS) - linear trend + one level-shift (step) per
  event + AR(1) errors, fitted by MLE. Sparse days are left missing: the
  Kalman filter handles NaNs, so data gaps are not filled with fake values.
* Difference series (e.g. Pfizer - Moderna) - shocks common to both vaccines
  cancel, isolating vaccine-specific events (a difference-in-differences view).
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

log = logging.getLogger(__name__)


@dataclass
class Event:
    date: pd.Timestamp
    name: str
    applies_to: list[str]


def load_events(path: str | Path) -> list[Event]:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)["events"]
    return [Event(pd.Timestamp(e["date"]), e["name"], list(e.get("applies_to", []))) for e in raw]


def load_series(path: str | Path, target: str, min_tweets: int) -> pd.Series:
    """Daily target series with sparse days set to NaN (no interpolation)."""
    ts = pd.read_csv(path, index_col=0, parse_dates=True)
    y = ts[target].where(ts["n_tweets"] >= min_tweets)
    return y.asfreq("D").rename(target)


# --------------------------------------------------------------------------- change points

def detect_changepoints(y: pd.Series, min_size: int = 14, penalty_scale: float = 3.0) -> pd.DataFrame:
    """PELT with an L2 cost on observed days only.

    Penalty = penalty_scale * sigma^2 * log(n), a BIC-type penalty where sigma
    is a robust (MAD of first differences) noise estimate, so the number of
    breaks adapts to the noise level rather than being hand-tuned.
    """
    import ruptures as rpt

    obs = y.dropna()
    if len(obs) < max(min_size, 2):
        raise ValueError("Not enough observed days for change-point detection")
    x = obs.to_numpy()
    sigma = 1.4826 * np.median(np.abs(np.diff(x) - np.median(np.diff(x)))) / np.sqrt(2)
    pen = penalty_scale * sigma ** 2 * np.log(len(x))
    bkps = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(x).predict(pen=pen)
    rows, start = [], 0
    for end in bkps:
        seg = obs.iloc[start:end]
        rows.append({"start": seg.index[0].date(), "end": seg.index[-1].date(),
                     "n_days": len(seg), "mean": seg.mean(), "sd": seg.std()})
        start = end
    out = pd.DataFrame(rows)
    out["shift_from_prev"] = out["mean"].diff()
    return out


# --------------------------------------------------------------------------- ITS

def usable_events(y: pd.Series, events: list[Event], series_name: str | None,
                  min_days: int = 14) -> list[Event]:
    """Events that apply to this series and have >= min_days observed days on each side
    within a +-60 day window (drops events inside data gaps or at the edges)."""
    keep = []
    for e in events:
        if series_name is not None and series_name not in e.applies_to:
            continue
        before = y[e.date - pd.Timedelta(days=60): e.date - pd.Timedelta(days=1)].notna().sum()
        after = y[e.date: e.date + pd.Timedelta(days=59)].notna().sum()
        # the week on each side must be observed, else the jump is confounded with a data gap
        near_before = y[e.date - pd.Timedelta(days=7): e.date - pd.Timedelta(days=1)].notna().sum()
        near_after = y[e.date: e.date + pd.Timedelta(days=6)].notna().sum()
        if before >= min_days and after >= min_days and near_before >= 5 and near_after >= 5:
            keep.append(e)
        else:
            log.info("Skip event %s (%s): %d obs before, %d after", e.date.date(), e.name, before, after)
    return keep


TREND = "trend"  # time regressor scaled to [0, 1]: keeps the MLE well-conditioned


def fit_its(y: pd.Series, events: list[Event], ar: int = 1, alpha: float = 0.05):
    """Linear trend + step per event + AR(p) errors, by exact MLE (Kalman filter, NaNs allowed).

    Returns (effects table, fitted result, exog). The time trend enters as a
    regressor scaled to [0, 1]: an unscaled 1..n index next to 0/1 step dummies
    makes the optimiser stall at its starting values when data are missing.
    """
    from statsmodels.stats.multitest import multipletests
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    n = len(y)
    exog = pd.DataFrame({TREND: np.arange(n) / max(n - 1, 1)}, index=y.index)
    for e in events:
        exog[e.name] = (y.index >= e.date).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(y, exog=exog, order=(ar, 0, 0), trend="c").fit(disp=False, maxiter=1000)
    # L-BFGS can flag a line-search stop at machine precision as non-converged;
    # a near-zero gradient is the real optimality check.
    grad = np.max(np.abs(res.mle_retvals.get("gopt", [np.inf])))
    if not res.mle_retvals.get("converged", False) and grad > 1e-3:
        raise RuntimeError(f"ITS MLE did not converge for {y.name}: max|gradient|={grad:.2e}")
    ci = res.conf_int(alpha=alpha)
    rows = [{"date": e.date.date(), "event": e.name, "effect": res.params[e.name],
             "ci_low": ci.loc[e.name, 0], "ci_high": ci.loc[e.name, 1], "p": res.pvalues[e.name]}
            for e in events]
    table = pd.DataFrame(rows)
    if len(table):
        table["p_holm"] = multipletests(table["p"], method="holm")[1]
    return table, res, exog


def trend_per_days(res, exog: pd.DataFrame, days: int = 30) -> float:
    return float(res.params[TREND] / max(len(exog) - 1, 1) * days)


def counterfactual(res, exog: pd.DataFrame) -> pd.DataFrame:
    """Fitted mean with and without event steps (AR noise excluded)."""
    p = res.params
    # SARIMAX's AR intercept is c, so the long-run level is c / (1 - sum(phi)).
    ar_sum = sum(float(v) for k, v in p.items() if k.startswith("ar.L"))
    base = p["intercept"] / (1 - ar_sum) + p[TREND] * exog[TREND]
    steps = [c for c in exog.columns if c != TREND]
    effects = exog[steps].mul(p[steps], axis=1).sum(axis=1) if steps else 0.0
    return pd.DataFrame({"no_events": base, "with_events": base + effects}, index=exog.index)


def placebo_shifts(y: pd.Series, events: list[Event], shifts=(-21, -14, -7, 0, 7, 14, 21),
                   ar: int = 1) -> pd.DataFrame:
    """Re-estimate each event effect with its date moved by `shifts` days (others fixed).

    A genuine, sharply-timed effect peaks at shift 0 and fades at fake dates; a
    similar effect at every shift means the step is picking up a gradual drift.
    """
    rows = []
    for target in events:
        for s in shifts:
            moved = [Event(e.date + pd.Timedelta(days=s), e.name, e.applies_to) if e is target else e
                     for e in events]
            try:
                table, _, _ = fit_its(y, moved, ar)
                r = table.loc[table["event"] == target.name].iloc[0]
                rows.append({"event": target.name, "shift_days": s, "effect": r["effect"], "p": r["p"]})
            except Exception as exc:  # a shifted date can make the model unidentified
                log.info("placebo %s %+d failed: %s", target.name, s, exc)
    return pd.DataFrame(rows)
