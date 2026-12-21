"""End-to-end orchestration: raw tweets -> sentiment series -> models -> report."""
from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .artifacts import write_json
from .aggregate import TARGETS, to_time_series
from .backtest import prepare_training, rolling_origin
from .config import Config, validate_config
from .data import load_tweets
from .diagnostics import ljung_box, stationarity_report
from .metrics import evaluate
from .models import MeanForecaster, NaiveForecaster, SeasonalNaiveForecaster, TrendARMAForecaster
from .sentiment import label_tweets

log = logging.getLogger(__name__)


def build_series(cfg: Config) -> pd.DataFrame:
    tweets = load_tweets(cfg.data)
    labelled = label_tweets(tweets, cfg.data.text_col, cfg.data.date_col, cfg.sentiment, cfg.aggregation)
    labelled.to_csv(Path(cfg.output.dir) / "labelled_tweets.csv", index=False)
    return to_time_series(labelled, cfg.data.date_col, cfg.aggregation)


def model_factories(cfg: Config, order: tuple | None = None) -> dict:
    """Model constructors. A fixed ARMA `order` skips the (costly) grid search."""
    mc = cfg.modeling
    f = {
        "mean": MeanForecaster,
        "naive": NaiveForecaster,
        "trend_arma": lambda: TrendARMAForecaster(mc.poly_degrees, mc.max_p, mc.max_q,
                                                  mc.criterion, order=order),
    }
    if mc.seasonal_period > 1:
        f["seasonal_naive"] = lambda: SeasonalNaiveForecaster(mc.seasonal_period)
    return f


def run(cfg: Config, series: pd.DataFrame | None = None) -> dict:
    validate_config(cfg)
    np.random.seed(cfg.output.seed)
    out = Path(cfg.output.dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    ts = build_series(cfg) if series is None else series
    ts.to_csv(out / "sentiment_timeseries.csv")
    mc = cfg.modeling
    if not isinstance(ts.index, pd.DatetimeIndex) or not ts.index.is_unique or not ts.index.is_monotonic_increasing:
        raise ValueError("Series needs a sorted, unique DatetimeIndex")
    if ts.index.freq is None:
        ts = ts.asfreq(cfg.aggregation.freq)
    # interpolated (sparse) days are model input but never scoring targets
    observed = (ts["n_tweets"] >= cfg.aggregation.min_tweets_per_period) & ts[mc.target].notna()
    y = ts[mc.target].where(observed).rename(mc.target)
    minimum_train = max(3 * cfg.backtest.horizon, mc.seasonal_period + 3, 10)
    earliest_cutoff = len(y) - cfg.backtest.horizon - (cfg.backtest.n_folds - 1) * cfg.backtest.step
    if len(y) - mc.test_size < minimum_train or earliest_cutoff < minimum_train:
        raise ValueError("Series too short for the configured hold-out and backtest windows")
    if y.notna().sum() < 3:
        raise ValueError("No usable sentiment series: fewer than three observed periods")
    diagnostic_y = prepare_training(y)
    m = max(mc.seasonal_period, 1)

    # 1. EDA + diagnostics
    plots.plot_series(ts, TARGETS, out / "figures" / "series.png")
    plots.plot_acf_pacf(diagnostic_y, out / "figures" / "acf_pacf.png")
    if mc.seasonal_period > 1 and len(y) >= 2 * mc.seasonal_period:
        plots.plot_decomposition(diagnostic_y, mc.seasonal_period, out / "figures" / "stl.png")
    diag = {"stationarity": stationarity_report(diagnostic_y), "ljung_box_raw_p": ljung_box(diagnostic_y)}
    log.info("Diagnostics: %s", diag)

    # 2. Chronological hold-out (no shuffling -> no look-ahead leakage)
    train, test = y.iloc[:-mc.test_size], y.iloc[-mc.test_size:]
    train = prepare_training(train)
    holdout, forecasts, order = {}, {}, None
    for name, make in model_factories(cfg).items():
        model = make().fit(train)
        forecasts[name] = model.predict(len(test))
        forecasts[name].to_csv(out / f"holdout_{name}.csv")
        holdout[name] = evaluate(test, forecasts[name], train, m, observed.iloc[-mc.test_size:].to_numpy())
        if isinstance(model, TrendARMAForecaster):
            order = model.order
            model.search_table().to_csv(out / "order_search.csv", index=False)
            diag["selected_order"] = dict(zip(("degree", "p", "q"), order))
            diag["selected_resid_ljung_box_p"] = ljung_box(model.result_.resid)
            (out / "trend_arma_summary.txt").write_text(str(model.result_.summary()), encoding="utf-8")
    plots.plot_forecasts(train, test, forecasts, out / "figures" / "holdout_forecast.png")
    holdout_df = pd.DataFrame(holdout).T.sort_values("mase")

    # 3. Each fold selects its order using only that fold's training window.
    bt = cfg.backtest
    factories = model_factories(cfg)
    backtest = pd.concat(
        [rolling_origin(y, make, bt.n_folds, bt.horizon, bt.step, m, observed).assign(model=name)
         for name, make in factories.items()],
        ignore_index=True,
    )
    backtest.to_csv(out / "backtest_folds.csv", index=False)
    bt_summary = (backtest.groupby("model")[["mae", "rmse", "mase", "coverage_95", "n_scored"]]
                  .agg({"mae": "mean", "rmse": "mean", "mase": "mean", "coverage_95": "mean", "n_scored": "sum"})
                  .sort_values("mase"))

    # 4. Refit the best model on all data and forecast forward
    scored = bt_summary.dropna(subset=["mase"])
    best = scored.index[0] if len(scored) else None
    (out / "forecast.csv").unlink(missing_ok=True)
    if best is None:
        log.warning("No backtest fold has observed test days - forecasting cannot be evaluated")
    else:
        factories[best]().fit(prepare_training(y)).predict(bt.horizon).to_csv(out / "forecast.csv")

    report = {
        "target": mc.target,
        "input_source": "provided_daily_aggregate" if series is not None else cfg.data.path,
        "n_observed_periods": int(observed.sum()),
        "n_periods": int(len(y)),
        "span": [str(y.index[0].date()), str(y.index[-1].date())],
        "diagnostics": diag,
        "holdout": holdout_df.round(4).to_dict(orient="index"),
        "backtest": bt_summary.round(4).to_dict(orient="index"),
        "best_model": best,
        "config": asdict(cfg),
        "evaluation": "Training-window-only interpolation and order selection; observed targets only",
    }
    write_json(out / "report.json", report)
    log.info("Hold-out:\n%s", holdout_df.round(4))
    log.info("Backtest (mean over folds):\n%s", bt_summary.round(4))
    log.info("Best model by backtest MASE: %s. Artifacts in %s", best, out.resolve())
    return report
