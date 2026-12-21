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
