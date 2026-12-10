"""Keep every measured run in one deterministic, version-controlled artifact."""

import gzip
import hashlib
import io
import json
from pathlib import Path

from revision.storage import all_runs

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    rows = all_runs()
    counts = {
        k: sum(r["configuration"]["study"] == k for r in rows)
        for k in ("capacity", "continual", "lexical", "reuse")
    }
    assert counts == {"capacity": 120, "continual": 40, "lexical": 10, "reuse": 5}, (
        counts
    )
    payload = {
        "schema_version": 1,
        "counts": counts,
        "description": "All measured reviewer-study runs; no published summary arrays",
        "runs": rows,
    }
    content = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as stream:
        stream.write(content)
    path = ROOT / "revision/results/runs.json.gz"
    path.write_bytes(buffer.getvalue())
    print(
        path,
        len(content),
        "raw bytes;",
        path.stat().st_size,
        "compressed bytes;",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )
