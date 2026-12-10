"""Checks on all saved rate/size/schedule experiments and locked confirmation."""

import json
from collections import Counter
from pathlib import Path

from revision.tuning import key, load
from revision.tuning_artifacts import plans, verify, verify_lexical

ROOT = Path(__file__).resolve().parents[1]


def test_every_declared_configuration_and_exposure_is_preserved():
    rows = load()
    checked = verify(rows)
    assert checked["runs"] == len(plans())
    assert checked["stages"] == {
        "screen": 42,
        "followup": 50,
        "confirmation": 50,
        "stress": 10,
    }


def test_confirmation_has_five_fresh_pairs_for_every_locked_condition():
    rows = load()
    selection = json.loads(
        (ROOT / "revision/tuning_results/selection.json").read_text()
    )
    discovery = [
        r for r in rows if r["configuration"]["stage"] in ("screen", "followup")
    ]
    assert (
        sorted(key(r["configuration"]) for r in discovery)
        == selection["discovery_run_keys"]
    )
    grouped = Counter()
    for r in rows:
        c = r["configuration"]
        if c["stage"] != "confirmation":
            continue
        assert c["seed"] not in {s["configuration"]["seed"] for s in discovery}
        assert c["stream_seed"] not in {
            s["configuration"]["stream_seed"] for s in discovery
        }
        grouped[c["profile"]["name"], c["exposure"], c["length"]] += 1
    assert len(grouped) == 10
    assert set(grouped.values()) == {5}


def test_stress_continues_new_roots_and_uses_fresh_instances():
    rows = load()
    for r in rows:
        c = r["configuration"]
        if c["stage"] != "stress":
            continue
        assert c["extended_roots"] and c["sessions"] == 20
        assert c["seed"] in range(54001, 54006)
        assert c["stream_seed"] in range(64001, 64006)
        assert len(r["sequences"]) == 48
        assert [r["sequences"][f"n{2 * s + 1}"][0] for s in range(0, 20, 3)] == list(
            range(12, 19)
        )


def test_lexical_rate_comparison_preserves_matched_base_and_exposure():
    assert verify_lexical()["runs"] == 25
