# Did people change their mind about the vaccine?

From December 2020 to November 2021 the mood about the Pfizer vaccine on Twitter went from clearly positive to slightly negative. It is easy to read that as people turning against it.

<p align="center"><img src="reports/figures/mood.png" width="820" alt="Weekly positive share minus negative share for Pfizer and Moderna tweets. Both fall during 2021"></p>

[Report in English](https://q-vietle.github.io/projects/vaccine-sentiment/) · [Report in Vietnamese](reports/report.md)

A language model running on my own computer labelled up to 60 tweets a day as positive, neutral or negative, 16,853 for Pfizer alone. The number above is the positive share minus the negative share. It breaks most sharply at the end of July 2021. None of the news events tested, such as the full approval in August, moved it by itself.

## Do the happy tweets run out?

Early tweets are full of people happy about their own shot. That has to end at some point.

<p align="center"><img src="reports/figures/own_jab.png" width="780" alt="Mood of tweets about the own jab and of all other tweets by month. Both fall, the other tweets from positive to negative"></p>

It does end: from 17% of the tweets to 5%. But that explains only about a fifth of the fall. The other tweets went from positive to negative by themselves.

## Are they the same people?

<p align="center"><img src="reports/figures/crowd.png" width="620" alt="The 258 accounts seen in both periods went from 0.15 to 0.08. Accounts seen in one period only went from 0.33 to minus 0.01"></p>

Of 7,790 accounts, only **258** show up both early and late in the year. Their mood moved by -0.08, which could be chance (95% interval -0.17 to 0.02). The large fall, -0.34, is between people who tweeted early and *other* people who tweeted late.

**So the data do not show that people changed their mind. A different crowd was talking.** Someone who is happy with a vaccine has little reason to keep tweeting about it. The 258 are not typical, since they tweet a lot, and my sample may have missed other returning accounts.

## What the late crowd talked about

<p align="center"><img src="reports/figures/topics.png" width="780" alt="Mood by topic early and late in the year. All topics except boosters fall"></p>

Almost every topic got more negative, even approval and effectiveness. Boosters are the exception.

## Can it be forecast?

<p align="center"><img src="reports/figures/forecast.png" width="700" alt="Forecast error of four methods. Trend plus ARMA 0.84, same as a week ago 1.14, same as last day 1.47, average so far 1.54"></p>

A trend with ARMA errors beats the simple guesses, but on only 26 days in four weeks, and the same days were used to choose the model. For AstraZeneca there were too few tweets to test it.

## How good are the labels?

The model agrees with people on 68% of 300 general tweets. Examples in the prompt did not help (66%). There are no human labels for vaccine tweets, so if the model misreads late tweets more often than early ones, it would not show. Labelling a few hundred comes first. The next step is to follow a fixed set of accounts, the only way to see a real change of mind.

## Data and code

<details>
<summary>Data</summary>

[All COVID-19 Vaccines Tweets](https://www.kaggle.com/datasets/gpreda/all-covid19-vaccines-tweets)
(Kaggle, G. Preda): ~228k tweets about Pfizer/BioNTech, Moderna, AstraZeneca, Covaxin,
Sputnik V, Sinopharm and Sinovac, Dec 2020 to Nov 2021 (about 23k mention Pfizer/BioNTech). It supersedes the earlier
Pfizer-only dataset with the same schema and a much longer time span.
Download `vaccination_all_tweets.csv` into `data/archive/` (the default configured
path), or pass `--data` to use another location.

By default only Pfizer tweets are kept (`data.keywords` in the config). Pass
`--keywords` with no values to analyse all vaccines, or e.g. `--keywords moderna`.

</details>

<details>
<summary>Pipeline, step by step</summary>

| Stage | Module | What it does |
|---|---|---|
| Ingest | `data.py` | parse dates, de-duplicate, keyword filter |
| Clean | `preprocess.py` | strip URLs, @handles, `#`, `RT`, HTML entities; keep casing, punctuation and emoji |
| Few-shot source | `tweeteval.py` | TweetEval sentiment (SemEval-2017): shots come from *train*, the benchmark from *test* |
| Annotate | `llm.py`, `sentiment.py` | Ollama chat with shots as prior turns, a JSON-schema-constrained label, `temperature=0` and a fixed seed, disk cache, retries; random sample of up to N tweets per day |
| Benchmark | `benchmark.py` | accuracy, macro-F1 and confusion matrix on a class-balanced TweetEval test sample |
| Aggregate | `aggregate.py` | daily `share_pos/neu/neg` and `polarity = share_pos - share_neg`; low-volume days are interpolated |
| Diagnose | `diagnostics.py`, `plots.py` | ADF + KPSS stationarity, Ljung-Box, ACF/PACF, STL |
| Model | `models.py` | mean (white noise), naive, seasonal naive, and polynomial trend + ARMA(p,q) chosen by AIC/BIC |
| Evaluate | `backtest.py`, `metrics.py` | chronological hold-out plus rolling-origin backtest, scored on observed (non-interpolated) days only; MAE, RMSE, MASE, 95% interval coverage |
| Explain | `analysis.py`, `explain.py` | PELT change points; ITS (trend + event steps + AR(1), MLE with missing days); Pfizer − Moderna difference series; placebo date shifts. Events are listed in `configs/events.yaml` |

**Limitations.** No human-labelled vaccine tweets are used, so annotator quality
is measured on general-domain TweetEval only. Labels on vaccine tweets are
LLM-generated (silver) and no error correction is applied, so systematic
annotator bias can show up in the series.

</details>

<details>
<summary>Try it without a GPU, Ollama or Kaggle</summary>

Python 3.10+ is required. Activate a virtual environment, then run:

```bash
python -m pip install -e ".[dev]"
vaxsent demo
python -m pytest -q
```

The demo needs no GPU, network, Kaggle data or Ollama. It creates synthetic daily
sentiment and exports the complete forecast pipeline to `outputs/demo/`.
Demo results are synthetic and do not describe real vaccine sentiment.

Daily aggregates from the existing annotation run are included in `reports/data/`.
Reproduce the real statistical results without rerunning annotation:

```bash
python scripts/reproduce.py              # full grid, several minutes
python scripts/reproduce.py --quick      # smaller grid for a first pass
vaxsent run --config configs/quick.yaml --series reports/data/pfizer_daily.csv --out outputs/offline
```

`reports/results/` contains the recomputed real-data artifacts and previously
saved TweetEval benchmark metrics. Raw tweet text and LLM caches are excluded
from Git. See the [data card](reports/data/README.md),
[methodology](docs/methodology.md) and [development guide](docs/development.md).

</details>

<details>
<summary>Run everything</summary>

```bash
pip install -e ".[dev]"
ollama pull qwen2.5:7b
ollama serve                                         # keep running in another terminal
vaxsent benchmark --config configs/default.yaml       # zero-shot vs human labels
vaxsent benchmark --config configs/default.yaml --mode few_shot
vaxsent run --config configs/default.yaml             # Pfizer, polarity series
vaxsent run --keywords moderna --out outputs/moderna
vaxsent run --keywords astrazeneca oxford vaxzevria --out outputs/astrazeneca
vaxsent run --target share_neg --out outputs/neg     # share of negative tweets
vaxsent run --keywords --out outputs/all_vaccines    # all vaccines
vaxsent analyze                                      # change points + event impacts across vaccines
pytest
```

Outputs in `outputs/`: `labelled_tweets.csv`, `sentiment_timeseries.csv`, `order_search.csv`,
`trend_arma_summary.txt`, `backtest_folds.csv`, `forecast.csv`, `report.json`,
and `figures/` (series, ACF/PACF, STL, hold-out forecast).
`forecast.csv` exists only when backtest scores permit selecting a model.
JSON metrics are null when evaluation is unavailable. Each backtest fold chooses
its own ARMA order and interpolates only within its training window.

</details>

<details>
<summary>Project layout</summary>

```
configs/default.yaml   all tunable parameters
src/vaxsent/           package (see the table above)
tests/                 unit and end-to-end tests on synthetic data
scripts/reproduce.py   offline reproduction from real daily aggregates
reports/data/          shareable daily aggregates, no tweet text
reports/results/       verified statistical artifacts and provenance
docs/                  methodology and development instructions
.github/workflows/     Linux/Windows CI, tests and offline demo
```

</details>
