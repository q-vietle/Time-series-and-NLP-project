"""`vaxsent analyze`: change points, event impacts and cross-vaccine comparison."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import (counterfactual, detect_changepoints, fit_its, load_events, load_series,  # noqa: E402
                       placebo_shifts, trend_per_days, usable_events)
from .config import Config  # noqa: E402
from .artifacts import write_json  # noqa: E402

log = logging.getLogger(__name__)


def _plot_changepoints(y: pd.Series, cps: pd.DataFrame, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y.index, y, lw=0.8, color="grey", label="daily")
    for _, r in cps.iterrows():
        ax.hlines(r["mean"], pd.Timestamp(r["start"]), pd.Timestamp(r["end"]), color="C3", lw=2.5)
    ax.hlines([], [], [], color="C3", lw=2.5, label="segment mean (PELT)")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_its(y: pd.Series, cf: pd.DataFrame, events, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(y.index, y, lw=0.8, color="grey", label="daily (gaps = sparse days)")
    ax.plot(cf.index, cf["with_events"], color="C0", lw=2, label="trend + event steps")
    ax.plot(cf.index, cf["no_events"], color="C0", lw=1.5, ls="--", label="counterfactual: no events")
    for e in events:
        ax.axvline(e.date, color="C1", lw=1, alpha=0.7)
        ax.text(e.date, ax.get_ylim()[1], e.name, rotation=90, va="top", ha="right", fontsize=7)
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plot_comparison(series: dict[str, pd.Series], events, path: Path):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for name, y in series.items():
        ax.plot(y.index, y.rolling(14, min_periods=7, center=True).mean(), lw=2, label=name)
    for e in events:
        ax.axvline(e.date, color="grey", lw=0.8, ls=":")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("polarity (14-day centred mean)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _analyze_one(name: str, y: pd.Series, events_for: list, ac, out: Path) -> dict:
    cps = detect_changepoints(y, ac.cp_min_size, ac.cp_penalty_scale)
    cps.to_csv(out / f"changepoints_{name}.csv", index=False)
    _plot_changepoints(y, cps, f"{name}: change points in {y.name}", out / f"changepoints_{name}.png")

    table, res, exog = fit_its(y, events_for, ac.its_ar)
    table.to_csv(out / f"its_{name}.csv", index=False)
    placebo = placebo_shifts(y, events_for, ar=ac.its_ar) if events_for else pd.DataFrame()
    placebo.to_csv(out / f"placebo_{name}.csv", index=False)
    (out / f"its_{name}_summary.txt").write_text(str(res.summary()), encoding="utf-8")
    _plot_its(y, counterfactual(res, exog), events_for, f"{name}: interrupted time series",
              out / f"its_{name}.png")
    log.info("%s change points:\n%s", name, cps.round(3).to_string(index=False))
    if len(table):
        log.info("%s ITS effects:\n%s", name, table.round(3).to_string(index=False))
    return {
        "n_observed_days": int(y.notna().sum()),
        "trend_per_30d": trend_per_days(res, exog, 30),
        "ar1": float(res.params.get("ar.L1", float("nan"))),
        "changepoints": cps.round(4).astype({"start": str, "end": str}).to_dict(orient="records"),
        "its": table.round(4).astype({"date": str}).to_dict(orient="records") if len(table) else [],
        "placebo": placebo.round(4).to_dict(orient="records"),
    }


def run_analysis(cfg: Config) -> dict:
    ac = cfg.analysis
    out = Path(ac.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    events = load_events(ac.events_path)

    series = {}
    for name, path in ac.series.items():
        if Path(path).exists():
            series[name] = load_series(path, ac.target, ac.min_tweets)
        else:
            log.warning("Series %s not found at %s - skipped", name, path)

    if not series:
        raise ValueError("No analysis series found; run vaxsent run first or configure analysis.series")
    summary = {}
    for name, y in series.items():
        summary[name] = _analyze_one(name, y, usable_events(y, events, name, ac.its_min_days), ac, out)

    # Difference series: shocks common to both vaccines cancel out.
    for a, b in ac.difference:
        if a not in series or b not in series:
            continue
        name = f"{a}_minus_{b}"
        d = (series[a] - series[b]).rename(f"{ac.target} ({a} - {b})")
        # events specific to exactly one of the two vaccines
        # (already filtered by vaccine here, hence series_name=None below)
        specific = [e for e in events if (a in e.applies_to) != (b in e.applies_to)]
        summary[name] = _analyze_one(name, d, usable_events(d, specific, None, ac.its_min_days), ac, out)

    if series:
        _plot_comparison(series, events, out / "comparison.png")
    write_json(out / "analysis.json", summary)
    log.info("Analysis artifacts in %s", out.resolve())
    return summary
