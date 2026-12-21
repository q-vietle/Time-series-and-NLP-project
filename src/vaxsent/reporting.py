"""Generate a compact empirical result table from completed run artifacts."""
import json
from pathlib import Path


def write_summary(root: str | Path) -> None:
    root = Path(root)
    lines = ["# Recomputed forecasting results", "",
             "Orders are selected independently in every training window. Metrics are",
             "unweighted means of scored folds. MASE uses the training weekly-naive scale.", "",
             "| Vaccine | Selected model | MASE | Naive MASE | 95% coverage | Scored days |",
             "|---|---|---|---|---|---|"]
    for name in ("pfizer", "moderna", "astrazeneca"):
        report = json.loads((root / name / "report.json").read_text(encoding="utf-8"))
        best = report["best_model"]
        if best is None:
            lines.append(f"| {name} | unavailable | — | — | — | 0 |")
            continue
        scores = report["backtest"][best]
        naive = report["backtest"]["naive"]["mase"]
        lines.append(f"| {name} | {best} | {scores['mase']:.3f} | {naive:.3f} | "
                     f"{scores['coverage_95']:.3f} | {scores['n_scored']} |")
    lines += ["", "These scores were used to select the model and are not an independent final test.",
              "The CSVs and JSONs in each vaccine directory contain fold details, diagnostics",
              "and the complete configuration. Annotation was not rerun.", ""]
    (root / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
