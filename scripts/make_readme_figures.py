"""Figures of the README and reports/readme_numbers.csv, from the tracked tables in reports/.

Run from the repository root: python scripts/make_readme_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vaxsent.analysis import load_events, usable_events

DATA, RESULTS, FIG = Path("reports/data"), Path("reports/results"), Path("reports/figures")
SEED, DRAWS = 42, 4000
BLUE, ORANGE, PALE, GREY, INK, MUTED, LINE = "#257de0", "#f47230", "#b9cfe8", "#9a9a9a", "#191919", "#666666", "#c2c2c2"
plt.rcParams.update({"savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": LINE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 11})
numbers = []


def note(name, value, low=np.nan, high=np.nan, source=""):
    numbers.append({"name": name, "value": value, "low": low, "high": high, "source": source})


def sentiment():
    fig, ax = plt.subplots(figsize=(9, 3.3))
    for name, color in [("pfizer", BLUE), ("moderna", ORANGE)]:
        day = pd.read_csv(DATA / f"{name}_daily.csv", index_col=0, parse_dates=True)
        note(f"labeled tweets, {name}", day.n_tweets.sum(), source=f"data/{name}_daily.csv")
        day = day[day.n_tweets >= 10]
        weight = day.n_tweets.resample("W").sum()
        week = (day.polarity * day.n_tweets).resample("W").sum() / weight.where(weight >= 50)
        ax.plot(week.index, week, color=color, lw=2, label=name.capitalize())
    ax.axhline(0, color=LINE, lw=.8)
    ax.set(ylabel="Positive share minus negative share")
    ax.set_title("Weekly sentiment of sampled tweets", pad=24)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1), ncols=2)
    fig.savefig(FIG / "sentiment.png")
    segments = pd.read_csv(RESULTS / "analysis/changepoints_pfizer.csv")
    note("Pfizer sentiment, first segment", segments["mean"].iloc[0], source=f"analysis/changepoints_pfizer.csv, {segments.start.iloc[0]} to {segments.end.iloc[0]}")
    note("Pfizer sentiment, last segment", segments["mean"].iloc[-1], source=f"analysis/changepoints_pfizer.csv, {segments.start.iloc[-1]} to {segments.end.iloc[-1]}")
    big = segments.loc[segments.shift_from_prev.abs().idxmax()]
    note("largest break in the Pfizer series", big.shift_from_prev, source=f"analysis/changepoints_pfizer.csv, {big.start}")


def own_shot():
    table = pd.read_csv(DATA / "own_shot_monthly.csv")
    table["total"] = table.tweets * table["mean"]
    wide = table.pivot(index="month", columns="own_shot", values=["tweets", "mean", "total"])
    share = wide["tweets"][True] / wide["tweets"].sum(axis=1)
    note("own-shot tweets, highest monthly share, %", 100 * share.max(), source=f"data/own_shot_monthly.csv, {share.idxmax()}")
    note("own-shot tweets, share in the last month, %", 100 * share.iloc[-1], source=f"data/own_shot_monthly.csv, {share.index[-1]}")
    early, late = wide.loc["2020-12":"2021-03"].sum(), wide.loc["2021-08":"2021-11"].sum()
    p = {k: v["tweets"][True] / v["tweets"].sum() for k, v in (("early", early), ("late", late))}
    m = {(k, g): v["total"][g] / v["tweets"][g] for k, v in (("early", early), ("late", late)) for g in (True, False)}
    mean = {k: p[k] * m[k, True] + (1 - p[k]) * m[k, False] for k in p}
    change = mean["late"] - mean["early"]
    # Kitagawa decomposition: the part of the change that comes from the share of own-shot tweets.
    mix = (p["late"] - p["early"]) * ((m["early", True] + m["late", True]) - (m["early", False] + m["late", False])) / 2
    note("change in mean label, Dec-Mar to Aug-Nov, all tweets", change, source="data/own_shot_monthly.csv")
    note("part of that change from fewer own-shot tweets, %", 100 * mix / change, source="data/own_shot_monthly.csv, Kitagawa decomposition")
    for k, name in (("early", "Dec-Mar"), ("late", "Aug-Nov")):
        note(f"mean label of all other tweets, {name}", m[k, False], source="data/own_shot_monthly.csv")
    fig, ax = plt.subplots(figsize=(8.6, 3))
    month = pd.to_datetime(wide.index)
    ax.plot(month, wide["mean"][True], "o-", color=ORANGE, lw=2, ms=5, label="Tweets about the author's own shot")
    ax.plot(month, wide["mean"][False], "o-", color=BLUE, lw=2, ms=5, label="All other tweets")
    ax.axhline(0, color=LINE, lw=.8)
    ax.set(ylabel="Mean label (-1 to 1)")
    ax.set_title("Sentiment of own-shot tweets and all other tweets", pad=24)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1), ncols=2)
    fig.savefig(FIG / "own_shot.png")


def accounts():
    table = pd.read_csv(DATA / "account_windows.csv")
    order = ["Dec-Mar / Aug-Nov", "Dec-Apr / Jul-Nov", "Dec-May / Jun-Nov"]
    rng = np.random.default_rng(SEED)
    mean = lambda v: v[rng.integers(0, len(v), len(v))].mean()
    rows = []
    for window in order:
        part = table[table.window == window]
        both = part[part.group == "both"]
        first, last = part.early[part.group == "early only"].to_numpy(), part.late[part.group == "late only"].to_numpy()
        change = (both.late - both.early).to_numpy()
        for group, value, draws, n in (("same", change.mean(), [mean(change) for _ in range(DRAWS)], len(both)),
                                       ("different", last.mean() - first.mean(), [mean(last) - mean(first) for _ in range(DRAWS)], len(first) + len(last))):
            low, high = np.quantile(draws, [.025, .975])
            rows.append((window, group, n, value, low, high))
            note(f"change, {group} accounts, {window}", value, low, high, f"data/account_windows.csv, {n:,} accounts")
        note(f"accounts, {window}", len(part), source="data/account_windows.csv")
        note(f"early mean, returning accounts, {window}", both.early.mean(), source="data/account_windows.csv")
        note(f"early mean, accounts seen early only, {window}", first.mean(), source="data/account_windows.csv")
    checks = pd.read_csv(DATA / "account_checks.csv")
    # The windows matched by creation time are computed above from the shareable table.
    for r in checks[(checks.window == "all tweets") | (checks.matched_by == "display name")].itertuples():
        note(f"{r.check}, {r.window}" + (f", matched by {r.matched_by}" if isinstance(r.matched_by, str) else ""), r.estimate, r.low, r.high, f"data/account_checks.csv, {r.accounts:,} accounts")

    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    for window, group, n, value, low, high in rows:
        y = -order.index(window) + (.14 if group == "same" else -.14)
        color = BLUE if group == "same" else ORANGE
        ax.plot([low, high], [y, y], color=color, lw=2)
        ax.plot(value, y, "o", color=color, ms=7, label={"same": "Same accounts in both periods", "different": "Different accounts"}[group] if window == order[0] else None)
        ax.text(.055, y, f"{n:,} accounts", color=INK, va="center", fontsize=9)
    ax.axvline(0, color=LINE, lw=1)
    ax.set_yticks([0, -1, -2], [w.replace(" / ", "\nto ") for w in order])
    ax.set(xlim=(-.42, .16), ylim=(-2.45, .45), xlabel="Change in mean sentiment, late period minus early period (95% interval)")
    ax.set_xticks([-.4, -.3, -.2, -.1, 0])
    ax.tick_params(axis="y", length=0)
    ax.set_title("Change within accounts and between accounts", pad=24)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1), ncols=2)
    fig.savefig(FIG / "accounts.png")


def events():
    day = pd.read_csv(DATA / "pfizer_daily.csv", index_col=0, parse_dates=True)
    observed = day.polarity.where(day.n_tweets >= 20)
    listed = [e for e in load_events("configs/events.yaml") if "pfizer" in e.applies_to]
    kept = {e.name for e in usable_events(observed, listed, "pfizer")}
    span = lambda a, b, e: int(observed[e.date + pd.Timedelta(days=a): e.date + pd.Timedelta(days=b)].notna().sum())
    windows = pd.DataFrame([dict(date=e.date.date(), event=e.name, observed_days_60_before=span(-60, -1, e), observed_days_60_after=span(0, 59, e),
                                 observed_days_7_before=span(-7, -1, e), observed_days_7_after=span(0, 6, e), used=e.name in kept) for e in listed])
    windows.to_csv(RESULTS / "analysis/event_windows_pfizer.csv", index=False)
    effects = pd.read_csv(RESULTS / "analysis/its_pfizer.csv")
    assert set(effects.event) == kept
    for r in effects.itertuples():
        note(f"level shift, {r.event}", r.effect, r.ci_low, r.ci_high, f"analysis/its_pfizer.csv, {r.date}")
    for r in windows[~windows.used].itertuples():
        note(f"skipped: {r.event}, observed days in the week before", r.observed_days_7_before, source="analysis/event_windows_pfizer.csv")
        note(f"skipped: {r.event}, observed days in the week after", r.observed_days_7_after, source="analysis/event_windows_pfizer.csv")
    pair = pd.read_csv(RESULTS / "analysis/its_pfizer_minus_moderna.csv").iloc[0]
    note(f"level shift, Pfizer minus Moderna, {pair.event}", pair.effect, pair.ci_low, pair.ci_high, f"analysis/its_pfizer_minus_moderna.csv, {pair.date}")
    placebo = pd.read_csv(RESULTS / "analysis/placebo_pfizer_minus_moderna.csv").query("event == @pair.event and shift_days != 0")
    note("same effect with the date moved by 1 to 3 weeks", placebo.effect.mean(), placebo.effect.min(), placebo.effect.max(), "analysis/placebo_pfizer_minus_moderna.csv, mean and range")
    labels = {"CDC ACIP reviews mRNA myocarditis": "June 23: CDC panel reviews\nmyocarditis after mRNA vaccines", "FDA full approval of Pfizer (Comirnaty)": "August 23: full FDA approval",
              "FDA authorises Pfizer booster": "September 22: booster authorized"}
    fig, ax = plt.subplots(figsize=(8.2, 2.3))
    for i, r in enumerate(effects.itertuples()):
        ax.plot([r.ci_low, r.ci_high], [-i, -i], color=BLUE, lw=2)
        ax.plot(r.effect, -i, "o", color=BLUE, ms=7)
        ax.text(.165, -i, f"{r.effect:+.2f} ({r.ci_low:+.2f} to {r.ci_high:+.2f})".replace("-0.00", "0.00").replace("-", "−"), color=INK, va="center", fontsize=9)
    ax.axvline(0, color=LINE, lw=1)
    ax.set_yticks([0, -1, -2], [labels[e] for e in effects.event])
    ax.set(xlim=(-.16, .3), ylim=(-2.5, .5), xlabel="Estimated shift in Pfizer sentiment (95% interval)")
    ax.set_xticks([-.1, 0, .1])
    ax.tick_params(axis="y", length=0)
    ax.set_title("Interrupted time series: estimated shift at each event")
    fig.savefig(FIG / "events.png")


def labels_topics_forecast():
    for mode in ("zero_shot", "few_shot"):
        b = json.loads((RESULTS / f"benchmark_qwen2.5-7b_{mode}.json").read_text())
        note(f"agreement with human labels, {mode}, %", 100 * b["accuracy"], source=f"{b['n']} TweetEval tweets")
        note(f"recall of neutral tweets, {mode}, %", 100 * b["per_class"]["neutral"]["recall"], source=f"{b['n']} TweetEval tweets")
    topics = pd.read_csv(DATA / "topics.csv")
    for r in topics.itertuples():
        half = 1.96 * r.sd / np.sqrt(r.tweets)
        note(f"mean label, {r.topic}, {r.period}", r.mean, r.mean - half, r.mean + half, f"data/topics.csv, {r.tweets} tweets")
    for vaccine in ("pfizer", "moderna"):
        folds = pd.read_csv(RESULTS / vaccine / "backtest_folds.csv")
        for model, score in folds.groupby("model").mase.mean().sort_values().items():
            note(f"forecast MASE, {vaccine}, {model}", score, source=f"{int(folds[folds.model == model].n_scored.sum())} days in {folds.fold.nunique()} weeks")


if __name__ == "__main__":
    for step in (sentiment, own_shot, accounts, events, labels_topics_forecast):
        step()
    out = pd.DataFrame(numbers)
    out[["value", "low", "high"]] = out[["value", "low", "high"]].astype(float).round(3)
    out.to_csv("reports/readme_numbers.csv", index=False)
    print(out.to_string(index=False))
