import json

import numpy as np
import pandas as pd
import pytest

from vaxsent.artifacts import write_json
from vaxsent.backtest import rolling_origin
from vaxsent.config import load_config
from vaxsent.llm import LLMAnnotator
from vaxsent.config import SentimentConfig


def test_backtest_imputes_without_future_values():
    y = pd.Series(np.arange(40, dtype=float), index=pd.date_range("2021-01-01", periods=40))
    y.iloc[30:33] = np.nan
    windows = []

    class Spy:
        def fit(self, train):
            windows.append(train.copy())
            self.train = train
            return self

        def predict(self, h):
            return pd.DataFrame({"mean": 0., "lower": -1., "upper": 1.},
                                index=pd.date_range(self.train.index[-1] + pd.Timedelta(days=1), periods=h))

    rolling_origin(y, Spy, n_folds=1, horizon=7, step=7)
    assert windows[0].iloc[-1] == 29  # future day 33 cannot influence missing train days
    y.iloc[33:] = 10000
    rolling_origin(y, Spy, n_folds=1, horizon=7, step=7)
    pd.testing.assert_series_equal(windows[0], windows[1])


@pytest.mark.parametrize("content", ["sentiment:\n  mode: invalid", "backtest:\n  horizon: 0",
                                     "modeling:\n  criterion: unknown", "data: []"])
def test_config_rejects_invalid_values(tmp_path, content):
    path = tmp_path / "invalid.yaml"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_config(path)


def test_artifacts_are_standard_json(tmp_path):
    path = tmp_path / "report.json"
    write_json(path, {"x": float("nan"), "y": [float("inf")]})
    assert json.loads(path.read_text()) == {"x": None, "y": [None]}


def test_cache_recovers_from_interrupted_append(tmp_path):
    path = tmp_path / "cache.jsonl"
    path.write_text('{"key":')
    ann = LLMAnnotator(SentimentConfig(cache_path=str(path)), shots=[],
                       chat=lambda _: '{"label": "neutral"}')
    assert ann.label_one("news") == "neutral"
    reloaded = LLMAnnotator(SentimentConfig(cache_path=str(path)), shots=[],
                            chat=lambda _: pytest.fail("A valid appended cache entry must survive restart"))
    assert reloaded.label_one("news") == "neutral"
