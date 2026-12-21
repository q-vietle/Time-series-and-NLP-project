"""TweetEval sentiment (SemEval-2017 Task 4A): human-labelled tweets.

Used for two things:
  * few-shot examples for the LLM prompt (sampled from the *train* split)
  * a benchmark of the LLM annotator (sampled from the *test* split)
Train and test never mix, so the benchmark is not contaminated by the shots.
"""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment"
LABELS = ["negative", "neutral", "positive"]  # TweetEval ids 0, 1, 2


def load_split(split: str, data_dir: str | Path) -> pd.DataFrame:
    """Return columns ``text``, ``label`` for split train | val | test (downloaded once)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    lines = {}
    for kind in ("text", "labels"):
        path = data_dir / f"{split}_{kind}.txt"
        if not path.exists():
            log.info("Downloading TweetEval %s_%s", split, kind)
            urllib.request.urlretrieve(f"{BASE_URL}/{split}_{kind}.txt", path)
        lines[kind] = path.read_text(encoding="utf-8").splitlines()
    if len(lines["text"]) != len(lines["labels"]):
        raise ValueError(f"TweetEval {split}: text/label length mismatch")
    return pd.DataFrame({"text": [t.strip() for t in lines["text"]],
                         "label": [LABELS[int(x)] for x in lines["labels"]]})


def stratified_sample(df: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    # shuffle, then keep the first n of each class = uniform sample without replacement
    return df.sample(frac=1, random_state=seed).groupby("label").head(n_per_class).reset_index(drop=True)


def few_shot_examples(data_dir: str | Path, per_class: int, seed: int) -> list[dict]:
    shots = stratified_sample(load_split("train", data_dir), per_class, seed)
    # interleave labels so the prompt does not end with a block of one class
    shots = shots.sample(frac=1, random_state=seed)
    return shots.to_dict(orient="records")
