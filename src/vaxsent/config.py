"""Typed configuration loaded from YAML."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    path: str = "data/archive/vaccination_all_tweets.csv"
    text_col: str = "text"
    date_col: str = "date"
    id_col: str = "id"
    keywords: list[str] = field(default_factory=lambda: ["pfizer", "biontech", "comirnaty"])


@dataclass
class SentimentConfig:
    """LLM annotator served by a local Ollama instance."""
    model: str = "qwen2.5:7b"
    host: str = "http://localhost:11434"
    mode: str = "zero_shot"                 # few_shot | zero_shot
    shots_per_class: int = 3                # TweetEval train examples per label
    domain_examples: list[dict] = field(default_factory=list)  # [{text, label}] extra in-domain shots
    temperature: float = 0.0
    seed: int = 42
    timeout: float = 120.0
    max_retries: int = 2
    workers: int = 4                        # concurrent requests (match OLLAMA_NUM_PARALLEL)
    max_tweets_per_period: int = 60         # stratified sample per period; 0 = label everything
    cache_path: str = "data/cache/llm_labels.jsonl"
    tweeteval_dir: str = "data/tweeteval"
    benchmark_size: int = 300               # TweetEval test tweets used for the benchmark


@dataclass
class AggregationConfig:
    freq: str = "D"
    min_tweets_per_period: int = 20
    fill_method: str = "time"


@dataclass
class ModelingConfig:
    target: str = "polarity"
    test_size: int = 14
    poly_degrees: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    max_p: int = 5
    max_q: int = 5
    criterion: str = "aic"
    seasonal_period: int = 7


@dataclass
class BacktestConfig:
    n_folds: int = 4
    horizon: int = 7
    step: int = 7


@dataclass
class AnalysisConfig:
    """Explanatory analysis across one or more sentiment series."""
    series: dict = field(default_factory=lambda: {
        "pfizer": "outputs/sentiment_timeseries.csv",
        "moderna": "outputs/moderna/sentiment_timeseries.csv",
        "astrazeneca": "outputs/astrazeneca/sentiment_timeseries.csv",
    })
    difference: list = field(default_factory=lambda: [["pfizer", "moderna"]])
    events_path: str = "configs/events.yaml"
    target: str = "polarity"
    min_tweets: int = 20           # days below this are treated as missing (not interpolated)
    cp_min_size: int = 14          # minimum segment length (days)
    cp_penalty_scale: float = 3.0
    its_ar: int = 1
    its_min_days: int = 14         # observed days required on each side of an event
    out_dir: str = "outputs/analysis"


@dataclass
class OutputConfig:
    dir: str = "outputs"
    seed: int = 42


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)
    modeling: ModelingConfig = field(default_factory=ModelingConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _build(cls: type, raw: dict[str, Any] | None):
    if raw is not None and not isinstance(raw, dict):
        raise ValueError(f"{cls.__name__} must be a YAML mapping")
    raw = raw or {}
    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, f in known.items():
        if name not in raw:
            continue
        ftype = f.default_factory if is_dataclass(f.default_factory) else None  # type: ignore[arg-type]
        kwargs[name] = _build(ftype, raw[name]) if ftype else raw[name]
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        cfg = Config()
    else:
        with open(path, encoding="utf-8") as fh:
            cfg = _build(Config, yaml.safe_load(fh))
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    """Reject unsupported options before starting expensive annotation or fitting."""
    if cfg.sentiment.mode not in {"zero_shot", "few_shot"}:
        raise ValueError("sentiment.mode must be zero_shot or few_shot")
    if cfg.modeling.target not in {"polarity", "share_pos", "share_neu", "share_neg"}:
        raise ValueError("Unsupported modeling.target")
    if cfg.modeling.criterion not in {"aic", "bic"}:
        raise ValueError("modeling.criterion must be aic or bic")
    for name, value in {
        "modeling.test_size": cfg.modeling.test_size,
        "backtest.n_folds": cfg.backtest.n_folds,
        "backtest.horizon": cfg.backtest.horizon,
        "backtest.step": cfg.backtest.step,
        "aggregation.min_tweets_per_period": cfg.aggregation.min_tweets_per_period,
        "sentiment.workers": cfg.sentiment.workers,
    }.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for value in [cfg.modeling.max_p, cfg.modeling.max_q, cfg.modeling.seasonal_period,
                  cfg.sentiment.max_retries, cfg.sentiment.max_tweets_per_period]:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("Model orders, seasonality, retries and sample limits must be nonnegative integers")
    if not cfg.modeling.poly_degrees or any(not isinstance(d, int) or d < 0 for d in cfg.modeling.poly_degrees):
        raise ValueError("modeling.poly_degrees must contain nonnegative integers")
    if cfg.sentiment.benchmark_size < 3 or cfg.sentiment.timeout <= 0:
        raise ValueError("Benchmark needs at least three tweets and timeout must be positive")
    if cfg.analysis.cp_min_size < 2 or cfg.analysis.its_ar < 0 or cfg.analysis.its_min_days < 1:
        raise ValueError("Invalid change-point or ITS window/order configuration")
