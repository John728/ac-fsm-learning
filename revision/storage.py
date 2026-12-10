"""Portable compressed results plus optional local per-run checkpoints."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "revision/results"


def key(configuration):
    return json.dumps(configuration, sort_keys=True, separators=(",", ":"))


@lru_cache(maxsize=1)
def archived():
    path = RESULTS / "runs.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    return {key(row["configuration"]): row for row in data["runs"]}


def all_runs():
    rows = dict(archived())
    for path in RESULTS.glob("*.json"):
        row = json.loads(path.read_text())
        if (
            isinstance(row, dict)
            and isinstance(row.get("configuration"), dict)
            and row["configuration"].get("study")
        ):
            rows[key(row["configuration"])] = row
    return [rows[k] for k in sorted(rows)]


def get(configuration):
    # Look up portable artifacts without requiring ignored intermediate caches.
    return archived().get(key(configuration))
