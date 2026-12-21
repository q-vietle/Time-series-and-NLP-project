"""Build an English analysis report from verified repository artifacts."""
from __future__ import annotations

import base64
from html import escape
import json
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"pfizer": "Pfizer/BioNTech", "moderna": "Moderna", "astrazeneca": "AstraZeneca"}
MODELS = {"trend_arma": "Trend + ARMA", "mean": "Historical mean", "naive": "Naive", "seasonal_naive": "Seasonal naive"}


def number(value, decimals=3):
    return "—" if value is None else f"{value:.{decimals}f}"


def row(cells, numeric=(), selected=False):
    output = ['<tr class="model-row">' if selected else "<tr>"]
    for i, value in enumerate(cells):
        attr = ' class="numeric"' if i in numeric else ""
        output.append(f"<td{attr}>{escape(str(value))}</td>")
    return "".join(output) + "</tr>"


def build() -> Path:
    reports = ROOT / "reports"
    results = reports / "results"
    analysis = json.loads((results / "analysis" / "analysis.json").read_text(encoding="utf-8"))
    saved = {name: json.loads((results / name / "report.json").read_text(encoding="utf-8")) for name in NAMES}
    keywords = {"pfizer": "pfizer, biontech, comirnaty", "moderna": "moderna", "astrazeneca": "astrazeneca, oxford, vaxzevria"}
    matches = {"pfizer": 22914, "moderna": 48752, "astrazeneca": 7919}
    data_rows, total = [], 0
    for name in NAMES:
        ts = pd.read_csv(reports / "data" / f"{name}_daily.csv")
        labelled, observed = int(ts.n_tweets.sum()), int((ts.n_tweets >= 20).sum())
        total += labelled
        data_rows.append(row([NAMES[name], keywords[name], f"{matches[name]:,}", f"{labelled:,}", f"{observed}/{len(ts)}"], numeric=(2, 3, 4)))

    benchmarks = []
    for mode, label in (("zero_shot", "Zero-shot (retained)"), ("few_shot", "Few-shot")):
        b = json.loads((results / f"benchmark_qwen2.5-7b_{mode}.json").read_text(encoding="utf-8"))
        benchmarks.append(row([label, number(b["accuracy"]), number(b["macro_f1"]),
                               *[number(b["per_class"][c]["f1"]) for c in ("negative", "neutral", "positive")]], numeric=(1, 2, 3, 4, 5)))

    diagnostics = []
    for name, report in saved.items():
        d = report["diagnostics"]["stationarity"]
        interpretation = "Conflicting test evidence" if name == "astrazeneca" else "Unit root not rejected; level stationarity rejected"
        diagnostics.append(row([NAMES[name], number(d["adf_p"]), number(d["kpss_p"]), interpretation], numeric=(1, 2)))
    segments = [row([s["start"], s["end"], s["n_days"], number(s["mean"]), number(s["shift_from_prev"])], numeric=(2, 3, 4))
                for s in analysis["pfizer"]["changepoints"]]

    def its_rows(name):
        return "\n".join(row([i["date"], i["event"], number(i["effect"]),
                              f'[{number(i["ci_low"])}, {number(i["ci_high"])}]', number(i["p_holm"], 4)], numeric=(2, 3, 4))
                         for i in analysis[name]["its"])

    placebo_rows = []
    placebo = pd.read_csv(results / "analysis" / "placebo_pfizer_minus_moderna.csv")
    for shift, group in placebo.groupby("shift_days", sort=True):
        values = group.set_index("event")["effect"]
        placebo_rows.append(row([f"{int(shift):+d} days" if shift else "Actual date (0)",
                                 number(values["FDA full approval of Pfizer (Comirnaty)"]),
                                 number(values["FDA authorises Moderna booster"])], numeric=(1, 2)))

    backtest_rows, holdout_rows = [], []
    for name, report in saved.items():
        if name == "astrazeneca":
            backtest_rows.append(row([NAMES[name], "Not evaluable", "—", "—", "—", "—", "0"], numeric=(2, 3, 4, 5, 6)))
            continue
        for model in MODELS:
            m = report["backtest"][model]
            backtest_rows.append(row([NAMES[name], MODELS[model], number(m["mae"]), number(m["rmse"]), number(m["mase"]),
                                      f'{m["coverage_95"] * 100:.1f}%', m["n_scored"]], numeric=(2, 3, 4, 5, 6), selected=model == "trend_arma"))
            m = report["holdout"][model]
            holdout_rows.append(row([NAMES[name], MODELS[model], number(m["mae"]), number(m["rmse"]), number(m["mase"]),
                                     f'{m["coverage_95"] * 100:.1f}%'], numeric=(2, 3, 4, 5), selected=model == "trend_arma"))

    def reduction(name, baseline):
        m = saved[name]["backtest"]
        return f'{100 * (1 - m["trend_arma"]["mae"] / m[baseline]["mae"]):.1f}'

    replacements = {
        "DATA_ROWS": "\n".join(data_rows), "LABELLED_TOTAL": f"{total:,}",
        "BENCHMARK_ROWS": "\n".join(benchmarks), "DIAGNOSTIC_ROWS": "\n".join(diagnostics),
        "SEGMENT_ROWS": "\n".join(segments), "PFIZER_ITS_ROWS": its_rows("pfizer"),
        "DIFFERENCE_ITS_ROWS": its_rows("pfizer_minus_moderna"), "PLACEBO_ROWS": "\n".join(placebo_rows),
        "BACKTEST_ROWS": "\n".join(backtest_rows), "HOLDOUT_ROWS": "\n".join(holdout_rows),
        "PFIZER_NAIVE_REDUCTION": reduction("pfizer", "naive"), "PFIZER_SEASONAL_REDUCTION": reduction("pfizer", "seasonal_naive"),
        "MODERNA_NAIVE_REDUCTION": reduction("moderna", "naive"), "MODERNA_MEAN_REDUCTION": reduction("moderna", "mean"),
    }
    html = (reports / "showcase.template.html").read_text(encoding="utf-8")
    for key, value in replacements.items():
        html = html.replace(f"__{key}__", value)
    for name, filename in {"COMPARISON": "comparison.png", "CHANGEPOINTS": "changepoints_pfizer.png",
                           "ITS": "its_pfizer_minus_moderna.png", "FORECAST": "holdout_forecast_pfizer.png"}.items():
        encoded = base64.b64encode((reports / "figures" / filename).read_bytes()).decode("ascii")
        html = html.replace(f"__IMAGE_{name}__", f"data:image/png;base64,{encoded}")
    assert not re.search(r"__[A-Z_]+__", html), "Unresolved report placeholder"
    destination = reports / "showcase.html"
    destination.write_text(html, encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(build())
