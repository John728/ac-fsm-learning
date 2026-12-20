import json

import numpy as np

from revision.campus_report import MODES, OUT, ROOT, SEEDS, common, figure_data, report


def test_reference_consistency():
    # A fixed reference with self-overlap 1 at both stages fixes the
    # corresponding column. The two old suffix rows violate that invariant.
    raw = json.loads((ROOT / "artifacts/published_summary.json").read_text())["campus"]
    before, after = (np.array(raw[k])[:6] for k in ("before", "after"))
    assert np.all(np.diag(before)[:4] == 1) and np.all(np.diag(after) == 1)
    assert np.array_equal(before[:4], after[:4])
    assert before[4, 1] == 0 and after[4, 1] == 0.10
    assert before[1, 4] == 0.10


def test_memberships_and_independent_capture():
    for seed in SEEDS:
        with np.load(OUT / f"{seed}.npz") as d:
            for mode in MODES:
                for key in (
                    "state",
                    "transition",
                    "output",
                    "old",
                    "targets",
                    "context",
                    "alt",
                    "noisy_states",
                ):
                    caps = d[mode + "_" + key]
                    assert caps.shape[-1] == 30
                    assert caps.min() >= 0 and caps.max() < 2000
                    assert (np.diff(np.sort(caps, axis=-1), axis=-1) > 0).all()
                np.testing.assert_array_equal(d["before_targets"], d[mode + "_targets"])
            for key in ("state", "transition", "input_mass", "noisy_states"):
                np.testing.assert_array_equal(d["before_" + key], d["readout_" + key])
            if seed == 41100:
                with np.load(ROOT / "revision/results/campus_populations.npz") as z:
                    for key in ("state", "output"):
                        np.testing.assert_array_equal(
                            z[key + "_before"], d["before_" + key]
                        )
                        np.testing.assert_array_equal(
                            z[key + "_after"], d["single_" + key]
                        )
            for a, b in zip(d["before_state"], d["gated_state"]):
                assert common(a, b) == len(set(a) & set(b))


def test_plotted_values():
    saved = json.loads((OUT / "summary.json").read_text())
    counts, targets = figure_data()
    assert counts.shape == (5, 6) and targets.shape == (4, 6)
    for i, seed in enumerate(SEEDS):
        row = report(seed)
        assert row == saved[str(seed)]
        assert counts[i].tolist() == row["gated"]["state"]
    for i, (word, mode) in enumerate(
        [(0, "before"), (0, "gated"), (1, "before"), (1, "gated")]
    ):
        np.testing.assert_allclose(
            targets[i],
            np.mean([v[mode]["target"][word] for v in saved.values()], axis=0) / 30,
        )
