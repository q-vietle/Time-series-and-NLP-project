"""Tweet-level labels -> regular time series of sentiment shares."""
from __future__ import annotations

import logging

import pandas as pd

from .config import AggregationConfig

log = logging.getLogger(__name__)

TARGETS = ["polarity", "share_pos", "share_neu", "share_neg"]


def to_time_series(df: pd.DataFrame, date_col: str, cfg: AggregationConfig) -> pd.DataFrame:
    """Share of each label per period, plus polarity = share_pos - share_neg in [-1, 1].

    Periods with too few labelled tweets give noisy shares, so they are masked
    and interpolated. Labelled-tweet count is kept for diagnostics.
    """
    if df.empty:
        raise ValueError("No labelled tweets; check the input data and Ollama connection")
    onehot = pd.get_dummies(df["label"]).reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    onehot.columns = ["share_pos", "share_neu", "share_neg"]
    onehot.index = df[date_col]
    g = onehot.astype(float).resample(cfg.freq)
    ts = g.mean()
    ts["polarity"] = ts["share_pos"] - ts["share_neg"]
    ts["n_tweets"] = g.size()
    sparse = ts["n_tweets"] < cfg.min_tweets_per_period
    ts.loc[sparse, TARGETS] = float("nan")
    log.info("%d/%d periods below %d tweets -> interpolated",
             int(sparse.sum()), len(ts), cfg.min_tweets_per_period)
    ts[TARGETS] = ts[TARGETS].interpolate(method=cfg.fill_method).bfill().ffill()
    ts.index.freq = cfg.freq
    return ts[TARGETS + ["n_tweets"]]
