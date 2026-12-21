"""Portable JSON artifacts: missing numerical results are null, never NaN."""
import json
import math
from pathlib import Path


def write_json(path: str | Path, value) -> None:
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item

    Path(path).write_text(json.dumps(clean(value), indent=2, default=str, allow_nan=False), encoding="utf-8")
