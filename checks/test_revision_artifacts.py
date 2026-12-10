"""Scientific consistency checks on the portable completed run artifact."""

import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "revision/results/runs.json.gz"


def records():
    with gzip.open(ARCHIVE, "rt") as stream:
        return json.load(stream)["runs"]


def test_campaign_has_all_five_pairs_without_duplicate_configurations():
    rows = records()
    keys = [json.dumps(r["configuration"], sort_keys=True) for r in rows]
    assert len(keys) == len(set(keys)) == 175
    counts = {
        k: sum(r["configuration"]["study"] == k for r in rows)
        for k in ("capacity", "continual", "lexical", "reuse")
    }
    assert counts == {"capacity": 120, "continual": 40, "lexical": 10, "reuse": 5}
    groups = {}
    for r in rows:
        cfg = {
            k: v
            for k, v in r["configuration"].items()
            if k not in ("seed", "stream_seed", "topology_seed")
        }
        groups.setdefault(json.dumps(cfg, sort_keys=True), []).append(r)
    assert all(len(v) == 5 for v in groups.values())


def test_frozen_states_and_session_accuracy_accounting():
    for r in records():
        cfg = r["configuration"]
        if cfg["study"] == "capacity" and cfg["beta"] == 0:
            assert r["state"]["same"] == 1
        if cfg["study"] == "continual":
            for s in r["sessions"]:
                nold = 8 + 2 * (s["session"] - 1)
                expected = (nold * s["old"]["accuracy"] + 2 * s["new"]["accuracy"]) / (
                    nold + 2
                )
                assert np.isclose(expected, s["all"]["accuracy"])
                if cfg["control"] in ("random", "consolidated"):
                    assert s["original_preservation"] == 1
                    assert s["previous_preservation"] == 1


def test_edit_decoders_respect_declared_channel_ceiling():
    for r in records():
        if r["configuration"]["study"] != "lexical":
            continue
        assert r["frozen_evaluation_verified"]
        for values in r["edits"].values():
            assert 0 <= values["channel_ceiling"] <= 1 + 1e-10
            assert values["neural"] <= values["channel_ceiling"] + 1e-10
            assert values["trie"] <= values["channel_ceiling"] + 1e-10


def test_example_heatmap_uses_recorded_memberships_without_masking():
    p = ROOT / "revision/results/campus_populations.npz"
    with np.load(p) as data:
        for stage in ("before", "after"):
            query = data["state_" + stage]
            ref = data["state_after"]
            actual = np.array(
                [[len(np.intersect1d(a, b)) / 30 for b in query] for a in ref]
            )
            np.testing.assert_allclose(actual, data[stage][:6])
