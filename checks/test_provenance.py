"""Ensure published reference artifacts cannot silently drift."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_reference_artifact_hashes():
    provenance = json.loads((ROOT / "artifacts/provenance.json").read_text())
    for name, expected in provenance["artifact_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name


def test_published_curves_have_complete_mean_sd_pairs():
    summary = json.loads((ROOT / "artifacts/published_summary.json").read_text())
    for series in [
        *summary["capacity"].values(),
        summary["continual"],
        summary["noise"],
    ]:
        for name, values in series.items():
            if name == "x":
                continue
            assert len(values) == len(series["x"])
            assert all(len(pair) == 2 and pair[1] >= 0 for pair in values)
    assert summary["continual"]["reuse"][-1] == [0.912, 0.004]
    assert summary["noise"]["random"][2] == [88.3, 1.4]
