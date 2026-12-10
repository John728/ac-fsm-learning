"""Pack and verify every parameter-study result and its provenance."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import platform
import subprocess
import zipfile
from collections import Counter
from datetime import UTC, datetime

from revision.tuning import CACHE, OUT, ROOT, key, load


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plans():
    configs = []
    for name in (
        "screen_plan.json",
        "additional_screen_plan.json",
        "followup_plan.json",
        "confirmation_plan.json",
        "stress_plan.json",
    ):
        path = OUT / name
        if path.exists():
            configs.extend(json.loads(path.read_text()))
    assert len(configs) == len({key(c) for c in configs}), (
        "Duplicate planned configurations"
    )
    return configs


def verify(rows):
    expected = {key(c) for c in plans()}
    actual = {key(r["configuration"]) for r in rows}
    assert expected == actual, (
        len(expected),
        len(actual),
        expected - actual,
        actual - expected,
    )
    assert len(rows) == len(actual)
    with zipfile.ZipFile(OUT / "executed_sources.zip") as z:
        known = {hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    known.add(digest(ROOT / "revision/tuning.py"))
    for r in rows:
        assert r["source_sha256"] in known
        c = r["configuration"]
        batch_count = c.get("sessions", 10)
        assert len(r["sessions"]) == batch_count
        assert len(r["accuracy_matrix"]) == batch_count + 1
        assert len(r["sequences"]) == 8 + 2 * batch_count
        for i, s in enumerate(r["sessions"], 1):
            nold = 8 + 2 * (i - 1)
            for metric in ("accuracy", "strict", "fractional"):
                expected = (nold * s["old"][metric] + 2 * s["new"][metric]) / (nold + 2)
                assert abs(s["all"][metric] - expected) < 1e-12
                assert 0 <= s["all"][metric] <= 1
            if c["exposure"] == "stopped" and s["epochs"] < c["maximum_epochs"]:
                assert s["new"]["strict"] == 1
                assert s["first_strict_acquisition"] == s["epochs"]
            if (
                c["exposure"] == "core_stopped"
                and s["first_strict_acquisition"] is not None
            ):
                assert s["core_epochs"] == s["first_strict_acquisition"]
                assert s["epochs"] == c["maximum_epochs"]
        assert r["final_noise"]["trials"] == c["noise_trials"]
    confirmation = [r for r in rows if r["configuration"]["stage"] == "confirmation"]
    if confirmation:
        assert {r["configuration"]["seed"] for r in confirmation} == set(
            range(52001, 52006)
        )
        assert {r["configuration"]["length"] for r in confirmation} == {6, 20}
        selected = json.loads((OUT / "selection.json").read_text())
        assert all(
            r["configuration"]
            in json.loads((OUT / "confirmation_plan.json").read_text())
            for r in confirmation
        )
        assert selected["confirmation_has_started"] is False
    return {
        "runs": len(rows),
        "stages": dict(Counter(r["configuration"]["stage"] for r in rows)),
        "configuration_coverage": "Exact equality with all declared plans",
        "source_coverage": "All worker source fingerprints present in executed sources or current module",
        "cohort_accounting": "All sessions satisfy weighted old/new/total identities",
        "selection": "Locked discovery selection retained; confirmation never used to replace it",
    }


def pack():
    rows = sorted(load(), key=lambda r: key(r["configuration"]))
    verification = verify(rows)
    payload = {
        "schema_version": 1,
        "description": "Every measured rate/size/schedule simulation, including unsuccessful discovery settings",
        "runs": rows,
    }
    content = (json.dumps(payload, separators=(",", ":")) + "\n").encode()
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as f:
        f.write(content)
    path = OUT / "runs.json.gz"
    path.write_bytes(buffer.getvalue())
    with gzip.open(path, "rt") as f:
        assert json.load(f)["runs"] == rows
    # The portable archive is authoritative; remove redundant ignored checkpoints.
    for p in CACHE.glob("*.json"):
        assert json.loads(p.read_text()) in rows
        p.unlink()
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))
    print("Packed bytes:", path.stat().st_size)


def manifest():
    verification = verify(load())
    lexical_verification = verify_lexical()
    files = [
        ROOT / "continual_tuning.ipynb",
        ROOT / "revision/TUNING_PROTOCOL.md",
        ROOT / "revision/TUNING_SYNTHESIS.md",
    ]
    files += (
        sorted(OUT.glob("*.json"))
        + sorted(OUT.glob("*.gz"))
        + sorted(OUT.glob("*.zip"))
    )
    files += [
        p
        for p in sorted((ROOT / "revision/tuning_figures").glob("*"))
        if p.suffix in (".png", ".pdf")
    ]
    files = [p for p in files if p.name != "manifest.json"]
    sources = [
        ROOT / "revision" / p
        for p in (
            "tuning.py",
            "tuning_report.py",
            "tuning_artifacts.py",
            "build_tuning_notebook.py",
            "tuning_stream.py",
            "lexical_tuning.py",
            "core.py",
            "studies.py",
            "positive_normalization.py",
            "normalization_divide.py",
            "normalize_positive.c",
        )
    ]
    result = {
        "schema_version": 1,
        "completed_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "matplotlib", "nbclient", "nbformat", "pyac")
        },
        "pyac_commit": subprocess.check_output(
            ["git", "-C", str(ROOT.parent / "pyac"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "verification": verification,
        "lexical_verification": lexical_verification,
        "artifacts": {
            str(p.relative_to(ROOT)): {"sha256": digest(p), "bytes": p.stat().st_size}
            for p in files
        },
        "current_source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
    }
    (OUT / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Manifest:", len(files), "artifacts")


def verify_lexical():
    from revision.lexical_tuning import configurations, moderate_configurations
    from revision.lexical_tuning import load as load_lexical

    rows = load_lexical()
    plan = json.loads((OUT / "lexical_plan.json").read_text())
    assert configurations() == plan
    moderate_plan = json.loads((OUT / "lexical_moderate_plan.json").read_text())
    assert moderate_plan == moderate_configurations()
    plan += moderate_plan
    assert len(rows) == len(plan) == 25
    assert {key(r["configuration"]) for r in rows} == {key(c) for c in plan}
    by_seed = {}
    with zipfile.ZipFile(OUT / "executed_sources.zip") as z:
        known = {hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    known.add(digest(ROOT / "revision/lexical_tuning.py"))
    for r in rows:
        assert r["source_sha256"] in known
        assert len(r["base_labels"]) == 28 and len(r["extension_labels"]) == 8
        assert len(r["sessions"]) == 8 and len(r["sequences"]) == 36
        c = r["configuration"]
        by_seed.setdefault(c["seed"], {})[c["profile"]["name"]] = r
        assert r["final_noise"]["trials"] == 10
        for i, s in enumerate(r["sessions"], 1):
            assert s["epochs"] == 20
            expected = ((27 + i) * s["old"]["strict"] + s["new"]["strict"]) / (28 + i)
            assert abs(expected - s["all"]["strict"]) < 1e-12
    for group in by_seed.values():
        if "lexical_original" in group:
            original = group["lexical_original"]
            reduced = group["lexical_post_base_inverse"]
        else:
            original = group["lexical_moderate_original"]
            reduced = group["lexical_moderate_core_1e-3"]
        assert original["base_weight_fingerprint"] == reduced["base_weight_fingerprint"]
        assert original["initial_noise"] == reduced["initial_noise"]
        assert all(r["order"] == original["order"] for r in group.values())
    return {
        "runs": 25,
        "paired_instances_per_comparison": 5,
        "base_weight_parity": "Original and reduced-rate conditions have bit-identical base weights",
        "exposure": "25 base epochs and 20 presentations per added word in every condition",
        "evaluation": "Frozen clean/noisy probes; ten paired noise draws per word; n is networks",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("pack", "manifest", "verify"))
    args = parser.parse_args()
    if args.action == "pack":
        pack()
    elif args.action == "manifest":
        manifest()
    else:
        print(json.dumps(verify(load()), indent=2))
