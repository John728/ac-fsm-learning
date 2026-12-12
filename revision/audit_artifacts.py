"""Coverage and source integrity for the separate final-audit bundle."""

from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
import subprocess
import zipfile

from revision.audit_chain import CONFIGS
from revision.audit_readout import CONFIGS as READOUT_CONFIGS
from revision.reviewer_audit import OUT, ROOT, configs, key, load


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(check_manifest=True):
    rows = load()
    chains = json.loads(gzip.decompress((OUT / "chain_runs.json.gz").read_bytes()))[
        "runs"
    ]
    readouts = json.loads(gzip.decompress((OUT / "readout_runs.json.gz").read_bytes()))[
        "runs"
    ]
    assert json.loads((OUT / "readout_plan.json").read_text()) == READOUT_CONFIGS
    assert len(readouts) == 5 and {key(r["configuration"]) for r in readouts} == {
        key(c) for c in READOUT_CONFIGS
    }
    plan = json.loads((OUT / "plan.json").read_text())
    chain_plan = json.loads((OUT / "chain_plan.json").read_text())
    assert plan == configs() and chain_plan == CONFIGS
    assert len(rows) == 25 and len(chains) == 5
    assert {key(r["configuration"]) for r in rows} == {key(c) for c in plan}
    assert {key(r["configuration"]) for r in chains} == {key(c) for c in chain_plan}
    with zipfile.ZipFile(OUT / "executed_sources.zip") as z:
        for r in rows + chains + readouts:
            for name, digest in r["source_sha256"].items():
                assert hashlib.sha256(z.read(name)).hexdigest() == digest, name
    original = json.loads(
        gzip.decompress((ROOT / "revision/results/runs.json.gz").read_bytes())
    )["runs"]
    populations = 0
    for r in rows + readouts:
        c = r["configuration"]
        if c["task"] == "lexical_group":
            assert {v["name"] for v in r["conditions"]} == {
                "original",
                "reduced",
                "freeze_learned",
                "lower_output",
            }
            assert len({v["base_fingerprint"] for v in r["conditions"]}) == 1
            assert len({tuple(v["order"]) for v in r["conditions"]}) == 1
            assert next(v for v in r["conditions"] if v["name"] == "freeze_learned")[
                "core_unchanged"
            ]
            for v in r["conditions"]:
                assert len(v["accuracy_matrix"]) == 9 and len(v["sessions"]) == 8
                assert len(v["final_noise"]["per_label"]) == 36
        elif c["task"] == "capacity":
            ref = next(
                v
                for v in original
                if all(
                    v["configuration"].get(k) == c[k]
                    for k in ["study", "q", "alphabet", "ns", "seed", "topology_seed"]
                )
                and v["configuration"]["beta"] == 0.003
            )
            assert r["initial_state"] == ref["initial_state"]
            assert (
                r["paths"] == ref["paths"]
                and r["symbol_updates"] == ref["symbol_updates"]
            )
        else:
            assert (
                len(r["train"]) == 30
                and len(r["unseen"]) == 480
                and len(r["long"]) == 216
            )
            assert not (set(map(tuple, r["train"])) & set(map(tuple, r["unseen"])))
            for epoch in ["0", "10", "50"]:
                for split in ["train", "unseen", "long"]:
                    assert len(r["history"][epoch][split]) == len(r[split])
                    for row in r["history"][epoch][split]:
                        for field in ["state", "transition"]:
                            cap = row[field]
                            assert len(cap) == len(set(cap)) == 30 and cap == sorted(
                                cap
                            )
                            assert 0 <= min(cap) <= max(cap) < 2000
                            populations += 1
                        assert len(row["scores"]) == 2
            if c["name"] == "frozen_random":
                for split in ["train", "unseen", "long"]:
                    assert [v["state"] for v in r["history"]["0"][split]] == [
                        v["state"] for v in r["history"]["50"][split]
                    ]
                    assert [v["transition"] for v in r["history"]["0"][split]] == [
                        v["transition"] for v in r["history"]["50"][split]
                    ]
    for r in readouts:
        ref = next(
            v
            for v in rows
            if v["configuration"]["task"] == "ends_ab"
            and v["configuration"]["name"] == "original"
            and v["configuration"]["seed"] == r["configuration"]["seed"]
        )
        for epoch in ["0", "10", "50"]:
            for split in ["train", "unseen", "long"]:
                for field in ["state", "transition"]:
                    assert [v[field] for v in r["history"][epoch][split]] == [
                        v[field] for v in ref["history"][epoch][split]
                    ]
    for r in chains:
        assert (
            len(r["conditions"]) == 3
            and len({c["base_fingerprint"] for c in r["conditions"]}) == 1
        )
        assert (
            r["sequences"]["campuses"][: len(r["sequences"]["campus"])]
            == r["sequences"]["campus"]
        )
        for c in r["conditions"]:
            assert [s["word"] for s in c["sessions"]] == ["campus", "campuses"]
            assert (
                len(c["accuracy_matrix"]) == 3 and len(c["accuracy_matrix"][-1]) == 30
            )
            if c["name"] == "freeze_learned":
                for s in c["sessions"]:
                    for p in s["populations"].values():
                        assert (
                            p["pre"] == p["post"]
                            and p["parent_pre"] == p["parent_post"]
                        )
    from revision.audit_report import suffix_machine

    suffix = suffix_machine(
        [r for r in rows if r["configuration"]["task"] == "ends_ab"]
    )
    learned = [r for r in suffix if r["name"] == "original"]
    assert len(learned) == 5
    assert all(
        r["distinct_four_states"]
        and r["observed_transition_checks"] == 448
        and r["transition_failures"] == 0
        for r in learned
    )
    manifest = OUT / "manifest.json"
    if check_manifest and manifest.exists():
        m = json.loads(manifest.read_text())
        for group in ["artifact_sha256", "current_source_sha256", "input_sha256"]:
            for name, digest in m[group].items():
                assert sha(ROOT / name) == digest, name
    return {
        "jobs": 35,
        "conditions": 60,
        "lexical_conditions": 20,
        "capacity_conditions": 5,
        "dfa_conditions": 20,
        "chain_conditions": 15,
        "actual_recorded_dfa_populations": populations,
    }


def write_manifest():
    result = verify(False)
    sources = [
        "reviewer_audit.py",
        "audit_chain.py",
        "audit_readout.py",
        "audit_report.py",
        "audit_artifacts.py",
        "build_audit_notebook.py",
    ]
    artifacts = [
        p for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json"
    ] + list((ROOT / "revision/audit_figures").glob("*"))
    artifacts += [
        ROOT / "revision" / name
        for name in [
            "AUDIT_PROTOCOL.md",
            "AUDIT_SYNTHESIS.md",
            "REVIEWER_RESPONSE_MAP.md",
        ]
    ]
    m = {
        "verification": result,
        "pyac_commit": subprocess.check_output(
            ["git", "-C", str(ROOT.parent / "pyac"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "environment": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "scipy", "matplotlib", "nbformat", "nbclient"]
        },
        "artifact_sha256": {
            str(p.relative_to(ROOT)): sha(p) for p in sorted(artifacts)
        },
        "current_source_sha256": {
            str((ROOT / "revision" / p).relative_to(ROOT)): sha(ROOT / "revision" / p)
            for p in sources
        },
        "input_sha256": {
            p: sha(ROOT / p)
            for p in [
                "artifacts/lexicon.json",
                "revision/results/runs.json.gz",
                "revision/followup_results/runs.json.gz",
            ]
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    assert verify() == result
    return result


if __name__ == "__main__":
    print(write_manifest())
