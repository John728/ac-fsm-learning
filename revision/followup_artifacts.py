"""Coverage, population integrity and execution provenance for the follow-up."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import zipfile
from collections import Counter, defaultdict

import numpy as np

from revision.joint_followup import OUT, ROOT, automaton_sets, load, state
from revision.tuning import key


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plans():
    for name in (
        "discovery",
        "additional_discovery",
        "confirmation",
        "size_discovery",
        "r31",
    ):
        assert (OUT / f"{name}_plan.json").exists(), f"Missing required plan: {name}"
    return [
        c
        for name in (
            "discovery",
            "additional_discovery",
            "confirmation",
            "size_discovery",
            "size_confirmation",
            "r31",
        )
        if (OUT / f"{name}_plan.json").exists()
        for c in json.loads((OUT / f"{name}_plan.json").read_text())
    ]


def verify(rows=None):
    rows = load() if rows is None else rows
    expected = {key(c) for c in plans()}
    actual = {key(r["configuration"]) for r in rows}
    assert expected == actual and len(actual) == len(rows), (len(expected), len(actual))
    with zipfile.ZipFile(OUT / "executed_sources.zip") as z:
        known = {hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}
    bases = defaultdict(set)
    orders = defaultdict(set)
    tasks = Counter()
    recurrent_tasks = defaultdict(list)
    for r in rows:
        c = r["configuration"]
        assert set(r["source_sha256"].values()) <= known
        tasks[c["task"]] += 1
        if c["task"] == "lexical":
            p = c["condition"]
            bases[
                (c["seed"], p.get("base_epochs", 25), p.get("n", 2000), p.get("k", 30))
            ].add(r["base_fingerprint"])
            orders[c["seed"]].add(tuple(r["order"]))
            assert len(r["sessions"]) == 8 and len(r["accuracy_matrix"]) == 9
            assert len(r["base_labels"]) == 28 and len(r["extension_labels"]) == 8
            assert r["final_noise"]["trials"] == c["noise_trials"]
            for i, s in enumerate(r["sessions"], 1):
                expected_rate = p["beta"] / (
                    np.sqrt(i) if p["schedule"] == "sqrt" else 1
                )
                assert abs(s["core_rate"] - expected_rate) < 1e-15
                assert s["epochs"] == p["epochs"]
                assert s.get("output_rate", 0.4) == p.get("output", 0.4)
                assert (
                    abs(
                        s["all"]["strict"]
                        - ((27 + i) * s["old"]["strict"] + s["new"]["strict"])
                        / (28 + i)
                    )
                    < 1e-12
                )
            assert set(r["final_noise"]["per_label"]) == set(
                r["base_labels"] + r["extension_labels"]
            )
        else:
            recurrent_tasks[(c["name"], c["seed"])].append(r)
            train, test, long = automaton_sets(c["automaton"])
            assert r["train"] == [list(s) for s in train]
            assert r["unseen"] == [list(s) for s in test]
            assert r["long"] == [list(s) for s in long]
            nq = 3 if c["automaton"] == "mod3" else 2
            frozen_caps = []
            for epoch, h in r["history"].items():
                assert epoch in ("0", "10", "50")
                centroids = np.asarray(h["centroids"])
                assert centroids.shape == (nq, 2000)
                assert np.allclose(centroids.sum(axis=1), 30)
                caps_by_split = {
                    "train": np.asarray(h["train_caps"]),
                    "unseen": np.asarray(h["unseen_caps"]),
                    "long": np.asarray(h["long_caps"]),
                }
                for split, histories in [
                    ("train", train),
                    ("unseen", test),
                    ("long", long),
                ]:
                    caps = caps_by_split[split]
                    assert caps.shape == (len(histories), 30)
                    assert caps.min() >= 0 and caps.max() < 2000
                    assert np.all(np.diff(caps, axis=1) > 0)
                    scores = centroids[:, caps].sum(axis=2).T
                    qs = np.array([state(c["automaton"], s) for s in histories])
                    hits = (scores.argmax(axis=1) == qs) & (
                        (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1
                    )
                    if split != "long":
                        measured = np.mean([hits[qs == q].mean() for q in range(nq)])
                        assert abs(measured - h[split]["state_decode"]) < 1e-12
                    else:
                        for length in (12, 20, 40):
                            ix = np.array([len(s) == length for s in histories])
                            measured = np.mean(
                                [hits[ix & (qs == q)].mean() for q in range(nq)]
                            )
                            assert (
                                abs(measured - h[f"length{length}"]["state_decode"])
                                < 1e-12
                            )
                loop = np.asarray(h["loop_caps"])
                overlap = np.array(
                    [[len(np.intersect1d(a, b)) / 30 for b in loop] for a in loop]
                )
                assert np.array_equal(overlap, h["loop_overlap"])
                frozen_caps.append(h["train_caps"])
            if c["name"] == "frozen_random":
                assert frozen_caps[0] == frozen_caps[1] == frozen_caps[2]
    assert all(len(v) == 1 for v in bases.values()), "Unpaired base weights"
    assert all(len(v) == 1 for v in orders.values()), "Unpaired word order"
    for paired in recurrent_tasks.values():
        assert len(paired) == 3
        for epoch in ("0", "10", "50"):
            for field in ("train_caps", "unseen_caps", "loop_caps"):
                assert all(
                    r["history"][epoch][field] == paired[0]["history"][epoch][field]
                    for r in paired
                ), "Terminal labels unexpectedly changed recurrent caps"
    selection = json.loads((OUT / "selection.json").read_text())
    assert set(selection["discovery_keys"]) == {
        key(c) for c in plans() if c.get("phase") == "discovery"
    }
    assert {c["seed"] for c in plans() if c.get("phase") == "confirmation"} == set(
        range(58001, 58006)
    )
    size_selection = json.loads((OUT / "size_selection.json").read_text())
    assert set(size_selection["discovery_keys"]) == {
        key(c) for c in plans() if c.get("phase") == "size_discovery"
    }
    size_confirmation = [c for c in plans() if c.get("phase") == "size_confirmation"]
    if size_selection["passes_joint_target"]:
        assert len(size_confirmation) == 5
        assert all(
            c["condition"] == size_selection["selected"] for c in size_confirmation
        )
        assert {c["seed"] for c in size_confirmation} == set(range(58001, 58006))
    else:
        assert not size_confirmation
    return {
        "runs": len(rows),
        "tasks": dict(tasks),
        "configuration_coverage": "Exact equality with all declared plans",
        "sources": "Every executed source hash is present in source ZIP",
        "pairing": "All lexical conditions share identical trained base weights within seed/area configuration/base budget, and addition order within seed",
        "populations": "Sorted unique caps; all centroid decoding and loop matrices recomputed from recorded neuron IDs",
        "frozen_control": "R3.1 frozen-core training caps identical at all three checkpoints",
        "label_invariance": "All three tasks have identical State caps on all shared training, unseen and loop histories at every checkpoint; only terminal labels differ",
        "selection": "Frozen discovery keys; five independent confirmation network/order pairs",
        "size_selection": "Separate enlargement screen; confirmation only when its prospective joint targets pass",
    }


def finalize():
    # Preserve earlier execution versions and add the final analysis/reproduction sources.
    with zipfile.ZipFile(
        OUT / "executed_sources.zip", "a", compression=zipfile.ZIP_DEFLATED
    ) as z:
        names = set(z.namelist())
        for name in (
            "revision/joint_followup.py",
            "revision/followup_report.py",
            "revision/followup_artifacts.py",
            "revision/build_followup_notebook.py",
            "revision/core.py",
            "revision/tuning.py",
            "revision/positive_normalization.py",
            "revision/normalization_divide.py",
            "revision/normalize_positive.c",
            "artifacts/lexicon.json",
            "requirements.txt",
            "checks/test_followup.py",
            "checks/test_followup_artifacts.py",
        ):
            arc = "final/" + name
            if arc not in names:
                z.write(ROOT / name, arc)
    result = verify()
    (OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    files = [p for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json"]
    files += list((ROOT / "revision/followup_figures").glob("*"))
    files += [
        ROOT / "continual_finetuning_and_r31.ipynb",
        ROOT / "revision/FOLLOWUP_PROTOCOL.md",
        ROOT / "revision/FOLLOWUP_SYNTHESIS.md",
    ]
    manifest = {
        "schema_version": 1,
        "experiment_parent_commit": "d89aab4fc2d2c7090a63f2ee7cfcccb1b435abea",
        "pyac_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT.parent / "pyac", text=True
        ).strip(),
        "python": platform.python_version(),
        "pyac_working_tree_clean": not subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT.parent / "pyac", text=True
        ).strip(),
        "input_sha256": {
            name: digest(ROOT / name)
            for name in ("artifacts/lexicon.json", "requirements.txt")
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "matplotlib", "nbformat", "nbclient")
        },
        "verification": result,
        "artifact_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
        "current_source_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in sorted((ROOT / "revision").glob("*.py"))
            if p.name.startswith(("joint_followup", "followup", "build_followup"))
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    finalize()
