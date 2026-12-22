"""Checks on the tracked tables behind the README."""
from pathlib import Path

import pandas as pd

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def test_account_table_holds_no_identifier():
    table = pd.read_csv(REPORTS / "data/account_windows.csv")
    assert list(table.columns) == ["window", "group", "early", "late"]
    assert table[["early", "late"]].melt().value.dropna().between(-1, 1).all()
    both = table.group == "both"
    assert table.loc[both, ["early", "late"]].notna().all().all()
    assert (table.loc[~both, ["early", "late"]].notna().sum(axis=1) == 1).all()


def test_account_table_agrees_with_the_unrounded_check():
    table = pd.read_csv(REPORTS / "data/account_windows.csv").query("group == 'both'")
    checks = pd.read_csv(REPORTS / "data/account_checks.csv").query("matched_by == 'creation time' and window != 'all tweets'").set_index("window")
    change = (table.late - table.early).groupby(table.window).agg(["size", "mean"])
    assert (change["size"] == checks.accounts.reindex(change.index)).all()
    assert ((change["mean"] - checks.estimate.reindex(change.index)).abs() < 0.005).all()


def test_monthly_counts_add_up_to_the_daily_series():
    monthly = pd.read_csv(REPORTS / "data/own_shot_monthly.csv")
    daily = pd.read_csv(REPORTS / "data/pfizer_daily.csv", index_col=0)
    assert monthly.tweets.sum() == daily.n_tweets.sum()


def test_estimated_and_skipped_events_match():
    windows = pd.read_csv(REPORTS / "results/analysis/event_windows_pfizer.csv")
    effects = pd.read_csv(REPORTS / "results/analysis/its_pfizer.csv")
    assert set(windows.event[windows.used]) == set(effects.event)
    assert not windows.used.all()
