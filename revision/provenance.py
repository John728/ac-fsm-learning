"""Capture executed sources and record final artifact integrity."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "revision/results"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def capture():
    # Preserve the unformatted sources used during the campaign as one artifact.
    if (RESULTS / "executed_sources.zip").exists():
        raise FileExistsError(
            "The executed-source recording is immutable; do not overwrite it with later edits."
        )
    versions = {p.name: p.read_bytes() for p in (ROOT / "revision").glob("*.py")}
    core = versions["core.py"].decode()
    versions["core_before_literal_freeze.py"] = core.replace(
        "        learn = bool(learn and self.beta != 0)\n", ""
    ).encode()
    followup = versions["followup.py"].decode()
    followup = followup.replace(
        "            from revision.storage import get\n            cfg={'study':'continual','control':'acquisition_stopped','seed':seed,'stream_seed':stream,'length':length,'maximum_epochs':12}\n            if out.exists() or get(cfg) is not None:return",
        "            if out.exists():return",
    )
    versions["followup_before_portable_cache.py"] = followup.encode()
    optimized = versions["positive_normalization.py"].decode()
    basic = (
        optimized.replace(
            "\nfrom revision.normalization_divide import divide,column_sum", ""
        )
        .replace(
            "column_sum(self.weights[key])",
            "np.asarray(self.weights[key].sum(axis=0)).ravel()",
        )
        .replace("divide(matrix,safe)", "matrix.data/=safe[matrix.indices]")
    )
    versions["normalization_numpy.py"] = basic.encode()
    versions["normalization_compiled_division.py"] = (
        optimized.replace("divide,column_sum", "divide")
        .replace(
            "column_sum(self.weights[key])",
            "np.asarray(self.weights[key].sum(axis=0)).ravel()",
        )
        .encode()
    )
    versions["normalize_positive.c"] = (
        ROOT / "revision/normalize_positive.c"
    ).read_bytes()
    with zipfile.ZipFile(
        RESULTS / "executed_sources.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for name, content in sorted(versions.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    print("Captured executed source versions")


def manifest():
    from revision.report import load

    data = load()
    counts = {k: len(v) for k, v in data.items()}
    assert counts == {"capacity": 120, "continual": 40, "lexical": 10, "reuse": 5}, (
        counts
    )
    for name in ("engine_validation.json", "normalization_validation.json"):
        assert all(
            r["max_weight_error"] == 0 for r in json.loads((RESULTS / name).read_text())
        )
    files = [
        ROOT / "reviewer_studies.ipynb",
        RESULTS / "runs.json.gz",
        RESULTS / "summary.json",
        RESULTS / "campus_populations.npz",
        RESULTS / "campus_example.json",
        RESULTS / "executed_sources.zip",
    ]
    files += sorted((ROOT / "revision/figures").glob("*.pdf")) + sorted(
        (ROOT / "revision/figures").glob("*.png")
    )
    sources = sorted((ROOT / "revision").glob("*.py")) + [
        ROOT / "revision/normalize_positive.c"
    ]
    known_hashes = {digest(p.read_bytes()) for p in sources}
    with zipfile.ZipFile(RESULTS / "executed_sources.zip") as archive:
        known_hashes.update(digest(archive.read(name)) for name in archive.namelist())
    reported_hashes = set()
    for rows in data.values():
        for run in rows:
            reported_hashes.update(run.get("code_sha256", {}).values())
            runtime_hash = run.get("normalization_execution", {}).get("source_sha256")
            if runtime_hash:
                reported_hashes.add(runtime_hash)
    assert reported_hashes <= known_hashes, reported_hashes - known_hashes
    packages = {}
    for name in ("numpy", "scipy", "matplotlib", "nbclient", "nbformat", "pyac"):
        packages[name] = importlib.metadata.version(name)
    obj = {
        "schema_version": 1,
        "completed_utc": datetime.now(UTC).isoformat(),
        "counts": counts,
        "model": "Unchanged four-area pyac AC model; only data, training exposure, State size and declared controls vary",
        "pyac_commit": subprocess.check_output(
            ["git", "-C", str(ROOT.parent / "pyac"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "python": platform.python_version(),
        "packages": packages,
        "statistics": "Mean and sample SD across five paired instances; noise draws averaged within network. Symbolic values deterministic on fixed corpus.",
        "verification": {
            "wrapper_vs_independent_native_network": "Every population and sparse weight equal, maximum error 0",
            "allocation_free_vs_original_normalization": "Every population and sparse weight equal through State size 8000, maximum error 0",
            "frozen_evaluation": "Weight fingerprints checked in experiment code",
            "reported_source_hash_coverage": "Every per-run fingerprint found in current sources or executed_sources.zip",
            "unit_and_artifact_checks": json.loads(
                (RESULTS / "verification.json").read_text()
            ),
        },
        "execution_note": "Native and validated bit-identical normalization execution variants were used. Raw run source hashes capture contents at completion; executed_sources.zip retains source variants before formatting.",
        "artifacts": {
            str(p.relative_to(ROOT)): {
                "sha256": digest(p.read_bytes()),
                "bytes": p.stat().st_size,
            }
            for p in files
        },
        "current_source_sha256": {
            str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sources
        },
    }
    (RESULTS / "manifest.json").write_text(json.dumps(obj, indent=2) + "\n")
    print("Recorded final manifest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-executed", action="store_true")
    args = parser.parse_args()
    capture() if args.capture_executed else manifest()
