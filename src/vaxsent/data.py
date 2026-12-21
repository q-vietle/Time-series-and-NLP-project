"""Raw data loading and validation."""
from __future__ import annotations

import logging
import re

import pandas as pd

from .config import DataConfig

log = logging.getLogger(__name__)


def load_tweets(cfg: DataConfig) -> pd.DataFrame:
    """Load tweets, parse dates, drop duplicates / empty rows."""
    df = pd.read_csv(cfg.path)
    missing = {cfg.text_col, cfg.date_col} - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    n0 = len(df)
    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=[cfg.text_col, cfg.date_col])
    df = df[df[cfg.text_col].astype(str).str.strip().ne("")]
    dedup_key = cfg.id_col if cfg.id_col in df.columns else cfg.text_col
    df = df.drop_duplicates(subset=dedup_key)
    if cfg.keywords:
        pattern = "|".join(re.escape(k) for k in cfg.keywords)
        haystack = df[cfg.text_col].astype(str)
        if "hashtags" in df.columns:
            haystack = haystack + " " + df["hashtags"].fillna("").astype(str)
        df = df[haystack.str.contains(pattern, case=False, regex=True)]
        log.info("Keyword filter %s kept %d tweets", cfg.keywords, len(df))
    df = df.sort_values(cfg.date_col).reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid tweets remain after cleaning and keyword filtering")
    log.info("Loaded %d tweets (%d dropped); range %s -> %s",
             len(df), n0 - len(df), df[cfg.date_col].min(), df[cfg.date_col].max())
    return df[[c for c in (cfg.id_col, cfg.date_col, cfg.text_col) if c in df.columns]]
