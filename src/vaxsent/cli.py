"""Command-line entry point.

    vaxsent benchmark   # LLM annotator vs human labels on TweetEval test
    vaxsent run         # tweets -> LLM labels -> time series -> forecasts
    vaxsent analyze     # change points, event impacts (ITS), cross-vaccine comparison
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import load_config, validate_config


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="COVID-19 vaccine tweet sentiment: LLM + time-series pipeline")
    ap.add_argument("command", nargs="?", default="run", choices=["run", "benchmark", "analyze", "demo"])
    ap.add_argument("--config", help="YAML configuration; default = configs/default.yaml when present")
    ap.add_argument("--series", help="run: reuse an aggregated sentiment CSV without Ollama")
    ap.add_argument("--data", help="override data.path")
    ap.add_argument("--keywords", nargs="*", help="override data.keywords (none = all vaccines)")
    ap.add_argument("--model", help="override sentiment.model (Ollama tag)")
    ap.add_argument("--mode", choices=["few_shot", "zero_shot"], help="override sentiment.mode")
    ap.add_argument("--target", help="override modeling.target")
    ap.add_argument("--out", help="override output.dir")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.command == "demo":
        from .demo import run_demo
        run_demo(args.out or "outputs/demo")
        return
    default_path = Path("configs/default.yaml")
    cfg = load_config(args.config or (default_path if default_path.exists() else None))
    if args.data:
        cfg.data.path = args.data
    if args.keywords is not None:
        cfg.data.keywords = args.keywords
    if args.model:
        cfg.sentiment.model = args.model
    if args.mode:
        cfg.sentiment.mode = args.mode
    if args.target:
        cfg.modeling.target = args.target
    if args.out:
        cfg.output.dir = args.out
        if args.command == "analyze":
            cfg.analysis.out_dir = args.out
    validate_config(cfg)
    if args.series and args.command != "run":
        ap.error("--series is available only for run")

    if args.command == "analyze":
        from .explain import run_analysis
        run_analysis(cfg)
    elif args.command == "benchmark":
        from .benchmark import run_benchmark
        run_benchmark(cfg)
    else:
        from .pipeline import run
        if args.series:
            import pandas as pd
            series = pd.read_csv(args.series, index_col=0, parse_dates=True)
            run(cfg, series=series)
        else:
            run(cfg)


if __name__ == "__main__":
    main()
