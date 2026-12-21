# Verified results

The vaccine directories contain full-grid statistical re-evaluation of the daily
aggregates in `../data/`. Orders are selected independently for each backtest fold
and missing training observations are filled using that window alone. Raw labels
were reused, not rerun. See [SUMMARY.md](SUMMARY.md) and `provenance.json`.

`analysis/` contains change-point, ITS, and placebo outputs. The benchmark JSONs
are historical local Qwen2.5:7b zero-/few-shot comparisons from the existing
300-tweet balanced TweetEval sample; they were preserved from the annotation run.

From the repository root, reproduce into a separate output directory:

```bash
python -m pip install -e ".[dev]"
python scripts/reproduce.py --out outputs/reproduced
```

The synthetic demo is not stored here. A quick reproduction uses a different
model grid and should be compared only with outputs using that same configuration.
Optimization can vary slightly across software/hardware environments. For exact
dependency versions used locally, see `../../requirements-tested.txt`.
