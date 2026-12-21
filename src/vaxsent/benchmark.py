"""Benchmark the LLM annotator on the human-labelled TweetEval test split."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .config import Config
from .llm import LLMAnnotator
from .tweeteval import LABELS, load_split, stratified_sample

log = logging.getLogger(__name__)


def classification_report(y_true, y_pred) -> dict:
    """Accuracy, per-class P/R/F1 and macro-F1 (missing predictions count as errors)."""
    y_true, y_pred = pd.Series(list(y_true)), pd.Series(list(y_pred))
    per_class = {}
    for c in LABELS:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        p = tp / max(int((y_pred == c).sum()), 1)
        r = tp / max(int((y_true == c).sum()), 1)
        per_class[c] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
    return {
        "n": len(y_true),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": sum(v["f1"] for v in per_class.values()) / len(LABELS),
        "per_class": per_class,
        "confusion": pd.crosstab(y_true, y_pred.fillna("invalid")).to_dict(),
    }


def run_benchmark(cfg: Config, annotator: LLMAnnotator | None = None) -> dict:
    sc = cfg.sentiment
    test = load_split("test", sc.tweeteval_dir)
    # balanced sample -> macro-F1 is not dominated by the majority (neutral) class
    test = stratified_sample(test, sc.benchmark_size // len(LABELS), sc.seed)
    annotator = annotator or LLMAnnotator(sc)
    pred = annotator.label_many(test["text"].tolist())
    report = {"model": sc.model, "mode": sc.mode, "n_shots": len(annotator.shots),
              **classification_report(test["label"], pred)}

    out = Path(cfg.output.dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"benchmark_{sc.model.replace(':', '-').replace('/', '-')}_{sc.mode}"
    test.assign(pred=pred).to_csv(out / f"{name}_predictions.csv", index=False)
    (out / f"{name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("TweetEval benchmark %s/%s: accuracy=%.3f macro-F1=%.3f",
             sc.model, sc.mode, report["accuracy"], report["macro_f1"])
    return report
