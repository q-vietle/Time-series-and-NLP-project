"""Export the report and supporting artifacts into a GitHub Pages project folder."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from build_showcase import ROOT, build


def export(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    html = build().read_text(encoding="utf-8")
    html = html.replace('href="../docs/', 'href="docs/')
    html = html.replace('<div class="document-type">',
                        '<p class="metadata"><a href="../index.html">Back to projects</a></p>\n    <div class="document-type">', 1)
    html = html.replace("Supporting-material links resolve within the repository.",
                        "Supporting-material links resolve within this project directory.")
    html = html.replace(
        '>Project repository</a> — code and execution instructions.',
        '>Project repository (access required)</a> — code and execution instructions.')
    html = html.replace(
        'Statistical analysis can be reproduced from saved aggregates without raw-tweet downloads or additional Ollama inference.',
        'Statistical analysis can be reproduced from saved aggregates without raw-tweet downloads or additional Ollama inference. '
        'Running the full pipeline requires access to the project repository; the daily aggregates and numerical results are shared with this report.')
    (destination / "index.html").write_text(html, encoding="utf-8")
    for directory in ("data", "results"):
        shutil.copytree(ROOT / "reports" / directory, destination / directory, dirs_exist_ok=True)
    (destination / "docs").mkdir(exist_ok=True)
    for filename in ("methodology.md", "event-sources.md"):
        shutil.copy2(ROOT / "docs" / filename, destination / "docs" / filename)
    shutil.copy2(ROOT / "reports" / "figures" / "comparison.png", destination / "preview.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.destination)
    print(args.destination.resolve())
