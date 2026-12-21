# Time-series and NLP project: COVID-19 vaccine sentiment

How did public sentiment towards the Pfizer/BioNTech vaccine evolve on Twitter,
and is it forecastable? Tweets are labelled positive / neutral / negative by a
**local LLM (Ollama)**. Zero- and few-shot prompting are benchmarked on the
human-labelled **TweetEval** test set; zero-shot was chosen. The labels are
aggregated into daily sentiment shares, which are then (1) segmented with
change-point detection, (2) related to vaccine news with interrupted time
series, including a Pfizer − Moderna difference series and placebo tests, and
(3) forecast with polynomial-trend + ARMA models against naive baselines.

**Results and discussion (Vietnamese): [reports/report.md](reports/report.md).**

**English analysis report: [reports/showcase.html](reports/showcase.html).** It
presents study design, methods, findings, and limitations in a simple document
layout. Tables and figures are embedded for offline reading. Rebuild it after
updating results with `python scripts/build_showcase.py`.

Published report: [GitHub Pages](https://q-vietle.github.io/projects/vaccine-sentiment/).
To prepare a Pages project folder with its supporting artifacts, run
`python scripts/export_pages_report.py PATH_TO_PAGES_PROJECT`.

The project is implemented as a reproducible, tested Python pipeline.

## Run offline first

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

## Data

[All COVID-19 Vaccines Tweets](https://www.kaggle.com/datasets/gpreda/all-covid19-vaccines-tweets)
(Kaggle, G. Preda): ~228k tweets about Pfizer/BioNTech, Moderna, AstraZeneca, Covaxin,
Sputnik V, Sinopharm and Sinovac, Dec 2020 to Nov 2021 (about 23k mention Pfizer/BioNTech). It supersedes the earlier
Pfizer-only dataset with the same schema and a much longer time span.
Download `vaccination_all_tweets.csv` into `data/archive/` (the default configured
path), or pass `--data` to use another location.

By default only Pfizer tweets are kept (`data.keywords` in the config). Pass
`--keywords` with no values to analyse all vaccines, or e.g. `--keywords moderna`.

## Pipeline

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

## Usage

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

## Project layout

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
