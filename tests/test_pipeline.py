import json

import numpy as np
import pandas as pd
import pytest

from vaxsent.aggregate import to_time_series
from vaxsent.backtest import rolling_origin
from vaxsent.benchmark import classification_report
from vaxsent.config import AggregationConfig, Config, DataConfig, SentimentConfig, load_config
from vaxsent.data import load_tweets
from vaxsent.llm import LLMAnnotator, build_messages, parse_label
from vaxsent.metrics import coverage, mase
from vaxsent.models import MeanForecaster, NaiveForecaster, SeasonalNaiveForecaster, TrendARMAForecaster
from vaxsent.pipeline import run
from vaxsent.preprocess import clean_text
from vaxsent.sentiment import label_tweets, sample_per_period

SHOTS = [{"text": "love it", "label": "positive"}, {"text": "hate it", "label": "negative"}]


def fake_chat(calls=None):
    """Keyword 'LLM': positive if 'great', negative if 'bad', else neutral."""
    def chat(messages):
        if calls is not None:
            calls.append(messages)
        text = messages[-1]["content"].lower()
        label = "positive" if "great" in text else "negative" if "bad" in text else "neutral"
        return json.dumps({"label": label})
    return chat


def _ar1(n=120, phi=0.6, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.05, n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = phi * y[t - 1] + e[t]
    return pd.Series(y + 0.1, index=pd.date_range("2021-01-01", periods=n, freq="D"), name="polarity")


def test_clean_text():
    assert clean_text("RT @user GREAT news!!! #Pfizer https://t.co/x &amp; :)") == "GREAT news!!! Pfizer & :)"


def test_keyword_filter(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({
        "id": [1, 2, 3, 3],
        "date": ["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-03"],
        "text": ["got my shot", "Moderna today", "PFIZER dose 2", "PFIZER dose 2"],
        "hashtags": ["['Pfizer']", None, None, None],
    }).to_csv(p, index=False)
    assert load_tweets(DataConfig(path=str(p)))["id"].tolist() == [1, 3]


def test_prompt_and_parsing():
    msgs = build_messages("x", SHOTS)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert parse_label('{"label": "Positive"}') == "positive"
    assert parse_label('{"label": "joy"}') is None
    assert parse_label("not json") is None


def test_annotator_caches_and_retries(tmp_path):
    cfg = SentimentConfig(cache_path=str(tmp_path / "c.jsonl"), workers=2, max_retries=1)
    calls = []
    ann = LLMAnnotator(cfg, chat=fake_chat(calls), shots=SHOTS)
    assert ann.label_many(["great", "bad", "meh"]) == ["positive", "negative", "neutral"]
    # new instance reads the on-disk cache -> no new LLM calls
    ann2 = LLMAnnotator(cfg, chat=fake_chat(calls), shots=SHOTS)
    assert ann2.label_many(["great"]) == ["positive"] and len(calls) == 3
    # a different prompt (shots) must not reuse cached labels
    LLMAnnotator(cfg, chat=fake_chat(calls), shots=SHOTS[:1]).label_one("great")
    assert len(calls) == 4

    bad = LLMAnnotator(SentimentConfig(cache_path=str(tmp_path / "d.jsonl"), max_retries=1),
                       chat=lambda m: "garbage", shots=[])
    assert bad.label_one("x") is None


def test_sampling_and_aggregation(tmp_path):
    dates = pd.date_range("2021-01-01", periods=10, freq="D").repeat(30)
    df = pd.DataFrame({"date": dates, "text": ["great", "bad", "ok"] * 100})
    assert sample_per_period(df, "date", "D", 12, 0).groupby("date").size().eq(12).all()

    scfg = SentimentConfig(cache_path=str(tmp_path / "c.jsonl"), max_tweets_per_period=0)
    lab = label_tweets(df, "text", "date", scfg, AggregationConfig(),
                       annotator=LLMAnnotator(scfg, chat=fake_chat(), shots=SHOTS))
    ts = to_time_series(lab, "date", AggregationConfig(min_tweets_per_period=5))
    assert np.allclose(ts["share_pos"], 1 / 3) and np.allclose(ts["polarity"], 0)
    assert np.allclose(ts[["share_pos", "share_neu", "share_neg"]].sum(axis=1), 1)


def test_classification_report():
    r = classification_report(["positive", "negative", "neutral", "neutral"],
                              ["positive", "neutral", "neutral", None])
    assert r["accuracy"] == 0.5
    assert r["per_class"]["positive"]["f1"] == 1.0 and r["per_class"]["negative"]["f1"] == 0.0


@pytest.mark.parametrize("model", [MeanForecaster(), NaiveForecaster(), SeasonalNaiveForecaster(7)])
def test_baselines_shape(model):
    y = _ar1()
    fc = model.fit(y).predict(10)
    assert list(fc.columns) == ["mean", "lower", "upper"]
    assert len(fc) == 10 and fc.index[0] == y.index[-1] + pd.Timedelta(days=1)
    assert (fc["lower"] <= fc["upper"]).all()


def test_trend_arma_recovers_ar1():
    m = TrendARMAForecaster(degrees=[0], max_p=2, max_q=2, criterion="bic").fit(_ar1(n=300))
    assert m.order[1] >= 1
    assert m.predict(5)["mean"].notna().all()


def test_backtest_folds():
    res = rolling_origin(_ar1(), MeanForecaster, n_folds=3, horizon=7, step=7)
    assert len(res) == 3 and res["cutoff"].is_monotonic_increasing


def test_metrics():
    assert coverage([1, 2, 3], [0, 0, 4], [2, 3, 5]) == pytest.approx(2 / 3)
    assert mase([1, 1], [1, 1], [0, 1, 0, 1]) == 0


def test_config(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("modeling:\n  bogus: 1\n")
    with pytest.raises(ValueError):
        load_config(p)
    cfg = load_config("configs/default.yaml")
    assert cfg.sentiment.mode == "zero_shot" and cfg.modeling.target == "polarity"
    assert len(cfg.sentiment.domain_examples) == 3


def test_end_to_end_on_series(tmp_path):
    y = _ar1(n=90)
    ts = pd.DataFrame({"polarity": y, "share_pos": y + 0.3, "share_neu": 0.4,
                       "share_neg": 0.3 - y, "n_tweets": 50})
    cfg = Config()
    cfg.output.dir = str(tmp_path)
    cfg.modeling.max_p = cfg.modeling.max_q = 1
    cfg.modeling.poly_degrees = [0, 1]
    report = run(cfg, series=ts)
    assert report["best_model"] in {"mean", "naive", "seasonal_naive", "trend_arma"}
    assert (tmp_path / "report.json").exists() and (tmp_path / "forecast.csv").exists()


def test_evaluate_scores_only_observed_points():
    from vaxsent.metrics import evaluate

    fc = pd.DataFrame({"mean": [0.0, 0.0, 0.0], "lower": -1.0, "upper": 1.0})
    r = evaluate([0.0, 5.0, 0.0], fc, [0, 1, 0, 1], observed=[True, False, True])
    assert r["mae"] == 0 and r["n_scored"] == 2
    assert evaluate([1.0], fc.iloc[:1], [0, 1], observed=[False])["n_scored"] == 0
