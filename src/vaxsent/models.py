"""Forecasters sharing a minimal fit/predict interface.

Every model returns a DataFrame indexed by future timestamps with columns
``mean``, ``lower``, ``upper`` (95% prediction interval).
"""
from __future__ import annotations

import itertools
import logging
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA

from .diagnostics import ljung_box

log = logging.getLogger(__name__)
Z95 = stats.norm.ppf(0.975)


def _future_index(y: pd.Series, h: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1], periods=h + 1, freq=y.index.freq)[1:]


def _frame(y: pd.Series, mean, half) -> pd.DataFrame:
    mean = np.broadcast_to(mean, np.shape(half)) if np.ndim(half) else mean
    return pd.DataFrame({"mean": mean, "lower": mean - half, "upper": mean + half},
                        index=_future_index(y, len(np.atleast_1d(half)) if np.ndim(half) else 1))


class Forecaster:
    name = "base"

    def fit(self, y: pd.Series) -> "Forecaster":
        raise NotImplementedError

    def predict(self, h: int) -> pd.DataFrame:
        raise NotImplementedError


class MeanForecaster(Forecaster):
    """Historical mean - the white-noise model from the original analysis."""
    name = "mean"

    def fit(self, y):
        self.y_, self.mu_, self.sd_ = y, y.mean(), y.std(ddof=1)
        return self

    def predict(self, h):
        half = np.full(h, Z95 * self.sd_ * np.sqrt(1 + 1 / len(self.y_)))
        return _frame(self.y_, self.mu_, half)


class NaiveForecaster(Forecaster):
    """Random walk: last value carried forward."""
    name = "naive"

    def fit(self, y):
        self.y_, self.sd_ = y, y.diff().std(ddof=1)
        return self

    def predict(self, h):
        half = Z95 * self.sd_ * np.sqrt(np.arange(1, h + 1))
        return _frame(self.y_, self.y_.iloc[-1], half)


class SeasonalNaiveForecaster(Forecaster):
    name = "seasonal_naive"

    def __init__(self, m: int = 7):
        self.m = m

    def fit(self, y):
        self.y_, self.sd_ = y, (y - y.shift(self.m)).std(ddof=1)
        return self

    def predict(self, h):
        mean = np.resize(self.y_.iloc[-self.m:].to_numpy(), h)
        half = Z95 * self.sd_ * np.sqrt(np.arange(h) // self.m + 1)
        return _frame(self.y_, mean, half)


@dataclass
class Candidate:
    degree: int
    p: int
    q: int
    aic: float
    bic: float
    lb_p: float


class TrendARMAForecaster(Forecaster):
    """Polynomial trend + ARMA(p, q) errors, estimated jointly by MLE.

    Formalises the original notebook's two-step procedure (OLS polynomial
    detrending, then eyeballing ACF/PACF of residuals to pick an ARMA order)
    into one state-space model. (degree, p, q) is chosen over a grid by
    AIC/BIC; candidates whose residuals fail Ljung-Box are ranked last, and
    candidates whose MLE did not converge are discarded.

    The trend enters as exog columns t, t^2, ... with t = index / len(train),
    so regressors stay O(1); a raw 1..n polynomial is badly conditioned and the
    optimiser can stall at its starting values.
    """
    name = "trend_arma"

    def __init__(self, degrees=(0, 1, 2), max_p=5, max_q=5, criterion="aic", order=None):
        self.degrees, self.max_p, self.max_q = list(degrees), max_p, max_q
        self.criterion = criterion
        self.order = order  # fixed (degree, p, q) skips the search
        self.search_: list[Candidate] = []

    def _trend(self, start: int, h: int, degree: int):
        if degree == 0:
            return None
        t = np.arange(start, start + h) / self.n_train_
        return np.column_stack([t ** k for k in range(1, degree + 1)])

    def _fit_one(self, y, degree, p, q, strict=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ARIMA(y, exog=self._trend(0, len(y), degree), order=(p, 0, q), trend="c").fit()
        grad = np.max(np.abs(res.mle_retvals.get("gopt", [0.0]))) if res.mle_retvals else 0.0
        if not res.mle_retvals.get("converged", True) and grad > 1e-3:
            if strict:  # order search: drop the candidate
                raise RuntimeError(f"MLE did not converge (max|grad|={grad:.1e})")
            log.warning("trend(%d)+ARMA(%d,%d) refit did not converge (max|grad|=%.1e)", degree, p, q, grad)
        return res

    def fit(self, y):
        self.y_, self.n_train_ = y, len(y)
        if self.order is None:
            self.search_ = []
            for d, p, q in itertools.product(self.degrees, range(self.max_p + 1), range(self.max_q + 1)):
                if p + q + d + 1 >= len(y) // 3:  # keep parameter count sane
                    continue
                try:
                    res = self._fit_one(y, d, p, q)
                except Exception as exc:  # some orders fail numerically; skip them
                    log.debug("order (%d,%d,%d) failed: %s", d, p, q, exc)
                    continue
                self.search_.append(Candidate(d, p, q, res.aic, res.bic, ljung_box(res.resid)))
            if not self.search_:
                raise RuntimeError("No ARMA candidate converged")
            best = min(self.search_, key=lambda c: (c.lb_p < 0.05, getattr(c, self.criterion)))
            self.order = (best.degree, best.p, best.q)
            log.info("Selected trend degree=%d ARMA(%d,%d)  %s=%.2f  Ljung-Box p=%.3f",
                     best.degree, best.p, best.q, self.criterion.upper(),
                     getattr(best, self.criterion), best.lb_p)
        self.result_ = self._fit_one(y, *self.order, strict=False)
        return self

    def predict(self, h):
        fc = self.result_.get_forecast(h, exog=self._trend(self.n_train_, h, self.order[0]))
        ci = fc.conf_int(alpha=0.05).to_numpy()
        return pd.DataFrame({"mean": np.asarray(fc.predicted_mean), "lower": ci[:, 0], "upper": ci[:, 1]},
                            index=_future_index(self.y_, h))

    def search_table(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(c) for c in self.search_]).sort_values(self.criterion)
