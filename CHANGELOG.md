# Changes

## 0.3.0

- Replaced the legacy PDF and Colab notebook with a Python package and Markdown report.
- Fixed forecast look-ahead from interpolation across train/test boundaries.
- Re-select trend/ARMA orders independently in each rolling-origin training window.
- Corrected the plotted SARIMAX long-run intercept in explanatory figures.
- Added offline synthetic demo and real daily aggregates for statistical reproduction.
- Added input/config validation, interrupted-cache recovery, portable JSON nulls,
  saved hold-out predictions, per-fold model orders, and configuration provenance.
- Added Windows/Linux CI, regression tests, dependency snapshot and methodology docs.
- Set zero-shot annotation as the default, matching the saved benchmark comparison.

The historical forecasting numbers must be recomputed under the corrected
evaluation. Aggregate-based reproduction does not independently validate the
original LLM labels.
