"""Explanatory analysis: change points, event selection, ITS."""
import numpy as np
import pandas as pd
import pytest

from vaxsent.analysis import Event, detect_changepoints, usable_events


def _step_series(n=200, at=100, jump=-0.3, seed=1):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.2, 0.05, n)
    y[at:] += jump
    return pd.Series(y, index=pd.date_range("2021-01-01", periods=n, freq="D"), name="polarity")


def test_changepoint_finds_step():
    cps = detect_changepoints(_step_series(), min_size=14)
    assert len(cps) == 2
    assert str(cps.loc[1, "start"]) == "2021-04-11"  # day 100
    assert cps.loc[1, "shift_from_prev"] == pytest.approx(-0.3, abs=0.03)


def test_usable_events_skips_gaps_and_other_vaccines():
    y = _step_series()
    y["2021-03-01":"2021-03-20"] = np.nan
    ev = [Event(pd.Timestamp("2021-03-10"), "in gap", ["pfizer"]),
          Event(pd.Timestamp("2021-04-11"), "ok", ["pfizer"]),
          Event(pd.Timestamp("2021-04-11"), "other vaccine", ["moderna"]),
          Event(pd.Timestamp("2021-07-15"), "too close to end", ["pfizer"])]
    assert [e.name for e in usable_events(y, ev, "pfizer")] == ["ok"]


def test_its_recovers_step():
    from vaxsent.analysis import fit_its

    table, res, _ = fit_its(_step_series(), [Event(pd.Timestamp("2021-04-11"), "step", ["pfizer"])])
    row = table.iloc[0]
    assert row["ci_low"] < -0.3 < row["ci_high"] and row["p"] < 0.001


def test_placebo_peaks_at_true_date():
    from vaxsent.analysis import placebo_shifts

    pl = placebo_shifts(_step_series(), [Event(pd.Timestamp("2021-04-11"), "step", ["pfizer"])])
    best = pl.loc[pl["effect"].abs().idxmax()]
    assert best["shift_days"] == 0


def test_counterfactual_uses_long_run_ar_intercept():
    from types import SimpleNamespace
    from vaxsent.analysis import counterfactual

    res = SimpleNamespace(params=pd.Series({"intercept": 0.1, "ar.L1": 0.5,
                                           "trend": -0.1, "event": 0.3}))
    exog = pd.DataFrame({"trend": [0., 1.], "event": [0., 1.]})
    cf = counterfactual(res, exog)
    assert cf["no_events"].tolist() == pytest.approx([0.2, 0.1])
    assert cf["with_events"].tolist() == pytest.approx([0.2, 0.4])
