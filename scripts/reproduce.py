"""Re-evaluate the checked-in daily aggregates without Kaggle or Ollama.

Run from the repository root: python scripts/reproduce.py [--quick]
"""
import argparse
import hashlib
import platform
import logging
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from vaxsent.config import load_config
from vaxsent.explain import run_analysis
from vaxsent.pipeline import run
from vaxsent.artifacts import write_json
from vaxsent.reporting import write_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="use degree 0–1 and p,q 0–1")
    parser.add_argument("--out", default="outputs/reproduced")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config("configs/quick.yaml" if args.quick else "configs/default.yaml")
    root = Path(args.out)
    series_paths = {}
    for vaccine in ("pfizer", "moderna", "astrazeneca"):
        cfg.data.keywords = {
            "pfizer": ["pfizer", "biontech", "comirnaty"],
            "moderna": ["moderna"],
            "astrazeneca": ["astrazeneca", "oxford", "vaxzevria"],
        }[vaccine]
        cfg.output.dir = str(root / vaccine)
        source = Path("reports/data") / f"{vaccine}_daily.csv"
        run(cfg, series=pd.read_csv(source, index_col=0, parse_dates=True))
        series_paths[vaccine] = str(root / vaccine / "sentiment_timeseries.csv")
    cfg.analysis.series = series_paths
    cfg.analysis.out_dir = str(root / "analysis")
    run_analysis(cfg)
    write_summary(root)
    write_json(root / "provenance.json", {
        "source": "Existing zero-shot daily aggregates; annotation was not rerun",
        "command": "python scripts/reproduce.py" + (" --quick" if args.quick else "") + f" --out {args.out}",
        "configuration": "configs/quick.yaml" if args.quick else "configs/default.yaml",
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in
                         ["numpy", "pandas", "scipy", "statsmodels", "matplotlib", "pyyaml", "ruptures"]},
        "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(Path("reports/data").glob("*.csv"))},
    })
    print(f"Reproduced artifacts: {root.resolve()}")


if __name__ == "__main__":
    main()
