"""Shareable tables behind the account, own-shot and topic results. Needs the raw tweets, which are not in Git.

Run from the repository root after `vaxsent run`:

    python scripts/build_account_tables.py

Reads outputs/labelled_tweets.csv (one label per sampled Pfizer tweet) and data/archive/vaccination_all_tweets.csv.
Writes to reports/data/:

- account_windows.csv  mean label of each account in an early and a late period, for three choices of the periods.
                       One row per account and window choice, shuffled, means rounded to two decimals, no account key.
- account_checks.csv   the same comparison with accounts matched by display name, and a within-account time trend.
- own_shot_monthly.csv, topics.csv  counts and mean labels.

No tweet text, account name, tweet ID or time stamp is written.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("reports/data")
SEED, DRAWS = 42, 4000
SCORE = {"positive": 1, "neutral": 0, "negative": -1}
# window name: last day of the early period (exclusive), first day of the late period
WINDOWS = {"Dec-Mar / Aug-Nov": ("2021-04-01", "2021-08-01"), "Dec-Apr / Jul-Nov": ("2021-05-01", "2021-07-01"),
           "Dec-May / Jun-Nov": ("2021-06-01", "2021-06-01")}
OWN_SHOT = (r"\b(?:my (?:first|1st|second|2nd|third|3rd|booster|vaccine|covid|pfizer|shot|jab|dose|\w+ (?:dose|shot|jab|vaccine))"
            r"|got (?:my|the|vaccinated|jabbed|a)|i(?:'m| am|m) (?:fully |now )?vaccinated|fully vaccinated today|just got"
            r"|dose (?:1|2|one|two) (?:done|of)|(?:first|second|1st|2nd) (?:dose|shot|jab) (?:done|today|complete|in)|i got|feeling|sore arm)\b")
TOPICS = {"Boosters": r"booster|third dose|3rd dose|third shot",
          "Approval and effectiveness": r"approv|authori[sz]|\bfda\b|\bema\b|efficacy|effective",
          "Children": r"\bchild|\bkids|\bteen|5-11|12-1",
          "Delta and variants": r"\bdelta\b|variant",
          "Mandates and passports": r"mandat|passport|coerc",
          "Side effects and deaths": r"side effect|adverse|death|\bdied\b|myocard|\bclot|injur|victim",
          "Company and money": r"profit|stock|\bceo\b|billion|share price|patent"}


def load():
    tweets = pd.read_csv("outputs/labelled_tweets.csv", dtype={"id": str}, parse_dates=["date"])
    raw = pd.read_csv("data/archive/vaccination_all_tweets.csv", dtype={"id": str}, usecols=["id", "user_name", "user_created"])
    tweets = tweets.merge(raw.drop_duplicates("id"), on="id", how="left", validate="one_to_one")
    assert tweets[["user_name", "user_created"]].notna().all().all()
    tweets["score"] = tweets.label.map(SCORE)
    return tweets


def periods(tweets, key, window):
    early_end, late_start = WINDOWS[window]
    early = tweets[tweets.date < early_end].groupby(key).score.mean()
    late = tweets[tweets.date >= late_start].groupby(key).score.mean()
    return pd.concat([early.rename("early"), late.rename("late")], axis=1)


def account_windows(tweets):
    """Accounts are matched by the time at which they were created. Display names can change and can be shared."""
    rng = np.random.default_rng(SEED)
    parts = []
    for window in WINDOWS:
        wide = periods(tweets, "user_created", window).round(2).reset_index(drop=True)
        wide = wide.iloc[rng.permutation(len(wide))]
        group = np.where(wide.notna().all(axis=1), "both", np.where(wide.late.isna(), "early only", "late only"))
        parts.append(wide.assign(window=window, group=group)[["window", "group", "early", "late"]])
    table = pd.concat(parts)
    table["order"] = table.group.map({"both": 0, "early only": 1, "late only": 2})
    return table.sort_values(["window", "order"], kind="stable").drop(columns="order")


def account_checks(tweets):
    rows = []
    for key, label in (("user_created", "creation time"), ("user_name", "display name")):
        for window in WINDOWS:
            wide = periods(tweets, key, window)
            change = (wide.late - wide.early).dropna().to_numpy()
            rng = np.random.default_rng(SEED)
            draws = change[rng.integers(0, len(change), (DRAWS, len(change)))].mean(axis=1)
            rows.append(dict(check="returning accounts, late minus early", matched_by=label, window=window, accounts=len(change),
                             estimate=change.mean(), low=np.quantile(draws, .025), high=np.quantile(draws, .975)))
        # Trend within accounts: score on time with one intercept per account, standard error clustered by account.
        month = (tweets.date - tweets.date.min()).dt.days / (365.25 / 12)
        span = month.max()
        groups = tweets[key]
        x = month - month.groupby(groups).transform("mean")
        y = tweets.score - tweets.score.groupby(groups).transform("mean")
        parts = pd.DataFrame({"xx": x * x, "xy": x * y}).groupby(groups).sum()
        parts = parts[parts.xx > 0]
        slope = parts.xy.sum() / parts.xx.sum()
        se = np.sqrt(((parts.xy - slope * parts.xx) ** 2).sum()) / parts.xx.sum()
        rows.append(dict(check="within-account trend, first to last day", matched_by=label, window="all tweets", accounts=len(parts),
                         estimate=slope * span, low=(slope - 1.96 * se) * span, high=(slope + 1.96 * se) * span))
    x = month - month.mean()
    rows.append(dict(check="trend over all tweets, first to last day", matched_by="", window="all tweets", accounts=tweets.user_created.nunique(),
                     estimate=(x * tweets.score).sum() / (x * x).sum() * span))
    return pd.DataFrame(rows)


def main():
    tweets = load()
    text = tweets.clean_text.str.lower()
    account_windows(tweets).to_csv(OUT / "account_windows.csv", index=False)
    account_checks(tweets).round(4).to_csv(OUT / "account_checks.csv", index=False)

    tweets["own_shot"] = text.str.contains(OWN_SHOT)
    tweets["month"] = tweets.date.dt.strftime("%Y-%m")
    tweets.groupby(["month", "own_shot"]).score.agg(tweets="size", mean="mean").round(4).reset_index().to_csv(OUT / "own_shot_monthly.csv", index=False)

    early_end, late_start = WINDOWS["Dec-Mar / Aug-Nov"]
    rows = []
    for period, part in (("Dec-Mar", tweets.date < early_end), ("Aug-Nov", tweets.date >= late_start)):
        for topic, words in TOPICS.items():
            hit = tweets.score[part & text.str.contains(words)]
            rows.append(dict(topic=topic, period=period, tweets=len(hit), share_of_tweets=len(hit) / part.sum(), mean=hit.mean(), sd=hit.std()))
    pd.DataFrame(rows).round(4).to_csv(OUT / "topics.csv", index=False)
    print("wrote account_windows.csv, account_checks.csv, own_shot_monthly.csv and topics.csv to", OUT)


if __name__ == "__main__":
    main()
