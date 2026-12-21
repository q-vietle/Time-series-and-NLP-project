"""Statistical diagnostics: stationarity and whiteness tests."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss


def stationarity_report(y: pd.Series, alpha: float = 0.05) -> dict:
    """ADF (H0: unit root) and KPSS (H0: stationary) - complementary tests."""
    y = y.dropna()
    if len(y) < 10 or y.nunique() < 2:
        return {"adf_stat": None, "adf_p": None, "kpss_stat": None,
                "kpss_p": None, "stationary": None, "reason": "Too few or constant observations"}
    with warnings.catch_warnings():
        # ADF: future return-type notice; KPSS: p outside its lookup table
        warnings.simplefilter("ignore")
        adf_stat, adf_p, *_ = adfuller(y, autolag="AIC")
        kpss_stat, kpss_p, *_ = kpss(y, regression="c", nlags="auto")
    return {
        "adf_stat": float(adf_stat), "adf_p": float(adf_p),
        "kpss_stat": float(kpss_stat), "kpss_p": float(kpss_p),
        "stationary": bool(adf_p < alpha and kpss_p > alpha),
    }


def ljung_box(resid: pd.Series | np.ndarray, lags: int = 10) -> float:
    """p-value of the Ljung-Box test (H0: residuals are white noise)."""
    resid = pd.Series(resid).dropna()
    lags = min(lags, max(1, len(resid) // 5))
    return float(acorr_ljungbox(resid, lags=[lags])["lb_pvalue"].iloc[0])
