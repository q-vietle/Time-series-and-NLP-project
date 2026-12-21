"""Tweet-level sentiment labels from the LLM annotator."""
from __future__ import annotations

import logging

import pandas as pd

from .config import AggregationConfig, SentimentConfig
from .llm import LLMAnnotator
from .preprocess import clean_text

log = logging.getLogger(__name__)


def sample_per_period(df: pd.DataFrame, date_col: str, freq: str, n: int, seed: int) -> pd.DataFrame:
    """Uniform random sample of at most n tweets per period.

    The target is a per-period *share*, so a fixed random sample per period is
    an unbiased estimate and bounds LLM cost regardless of tweet volume.
    """
    if n <= 0:
        return df
    shuffled = df.sample(frac=1, random_state=seed)
    return shuffled.groupby(shuffled[date_col].dt.to_period(freq)).head(n).sort_values(date_col)


def label_tweets(df: pd.DataFrame, text_col: str, date_col: str, cfg: SentimentConfig,
                 agg: AggregationConfig, annotator: LLMAnnotator | None = None) -> pd.DataFrame:
    sample = sample_per_period(df, date_col, agg.freq, cfg.max_tweets_per_period, cfg.seed)
    log.info("Sampled %d/%d tweets (max %d per period)", len(sample), len(df), cfg.max_tweets_per_period)
    annotator = annotator or LLMAnnotator(cfg)
    cleaned = sample[text_col].map(clean_text)
    out = sample.assign(clean_text=cleaned, label=annotator.label_many(cleaned.tolist()))
    n_fail = int(out["label"].isna().sum())
    if n_fail:
        log.warning("%d tweets without a valid label are dropped", n_fail)
    out = out.dropna(subset=["label"])
    log.info("Label distribution:\n%s", out["label"].value_counts(normalize=True).round(3))
    return out
