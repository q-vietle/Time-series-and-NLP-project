# Development and troubleshooting

From the repository root, create a Python 3.10+ virtual environment and install:

```bash
python -m venv .venv
python -m pip install -e ".[dev]"
python -m pytest -q
vaxsent demo
```

Activate `.venv` first: `.venv\Scripts\Activate.ps1` on PowerShell or
`source .venv/bin/activate` on Linux/macOS. CI runs tests and the offline demo on
Windows/Linux with Python 3.10/3.12. It does not run external model inference.

Tests cover input filtering, prompt parsing, retries and caches, sampling,
aggregation, forecasting, missing-target metrics, training-window interpolation,
configuration validation, change points, ITS and placebo shifts. The model grid
is intentionally small in tests so they can run without a GPU or network.

## Operational issues

- Missing input CSV: place the Kaggle file at
  `data/archive/vaccination_all_tweets.csv` or pass `--data PATH`.
- No valid tweets: check text/date columns and the keyword filter. `--keywords`
  with no values keeps all vaccines.
- Ollama failures: start `ollama serve`, pull the configured model, and check
  `sentiment.host`. Set `workers: 1` for a low-memory machine. Failed labels are
  excluded rather than assigned a default sentiment.
- Interrupted annotation: rerun the same command. Valid cache records survive
  restarts; malformed partial records are skipped with a warning. Changing prompt,
  model name, seed or temperature invalidates reuse. Replacing model weights under
  the same tag requires a new cache file.
- Too-short series: reduce hold-out/backtest sizes or collect more observations.
- Null scores: the test windows have no observed targets or the MASE training
  scale is zero. They are not successful forecasts.
- Large model grid: use `--config configs/quick.yaml` for a first pass. Full
  reproduction refits the full grid in every fold and may take several minutes.

Research results, configuration, and generated figures should be reviewed
together when changing model behavior. Never publish synthetic demo output as
an empirical result. Dependencies in `requirements-tested.txt` record the local
validated environment; `pyproject.toml` declares the supported installation ranges.

## Data

[All COVID-19 Vaccines Tweets](https://www.kaggle.com/datasets/gpreda/all-covid19-vaccines-tweets)
(Kaggle, G. Preda): ~228k tweets about Pfizer/BioNTech, Moderna, AstraZeneca, Covaxin,
Sputnik V, Sinopharm and Sinovac, Dec 2020 to Nov 2021 (about 23k mention Pfizer/BioNTech). It supersedes the earlier
Pfizer-only dataset with the same schema and a much longer time span.
Download `vaccination_all_tweets.csv` into `data/archive/` (the default configured
path), or pass `--data` to use another location.

By default only Pfizer tweets are kept (`data.keywords` in the config). Pass
`--keywords` with no values to analyse all vaccines, or e.g. `--keywords moderna`.

## Pipeline stages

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

## Full pipeline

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

After `vaxsent run`, `python scripts/build_account_tables.py` writes the shareable account, own-shot
and topic tables, and `python scripts/make_readme_figures.py` rebuilds the README figures.

## Project layout

```
configs/default.yaml   all tunable parameters
src/vaxsent/           package (see the table above)
tests/                 unit and end-to-end tests on synthetic data
scripts/reproduce.py   offline reproduction from real daily aggregates
scripts/build_account_tables.py   shareable tables from the raw tweets
scripts/make_readme_figures.py    README figures and reports/readme_numbers.csv
reports/data/          shareable daily aggregates, no tweet text
reports/results/       verified statistical artifacts and provenance
docs/                  methodology and development instructions
.github/workflows/     Linux/Windows CI, tests and offline demo
```
