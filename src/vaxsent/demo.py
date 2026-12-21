"""Deterministic offline demo. Synthetic data are not research evidence."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .pipeline import run


def run_demo(out: str = "outputs/demo") -> dict:
    rng = np.random.default_rng(42)
    n = 120
    polarity = np.clip(0.3 - np.arange(n) * 0.002 + rng.normal(0, 0.045, n), -0.5, 0.5)
    ts = pd.DataFrame({"polarity": polarity, "share_pos": (0.6 + polarity) / 2,
                       "share_neu": 0.4, "share_neg": (0.6 - polarity) / 2, "n_tweets": 60},
                      index=pd.date_range("2021-01-01", periods=n, freq="D", name="date"))
    ts.loc[ts.index[40:44], "n_tweets"] = 0
    cfg = Config()
    cfg.output.dir = out
    cfg.modeling.poly_degrees = [0, 1]
    cfg.modeling.max_p = cfg.modeling.max_q = 1
    report = run(cfg, series=ts)
    Path(out, "SYNTHETIC_DATA.txt").write_text(
        "Offline synthetic demonstration; these results do not describe real vaccine sentiment.\n",
        encoding="utf-8")
    return report
