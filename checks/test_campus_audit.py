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
    matrices = figure_data()
    for seed in SEEDS:
        assert report(seed) == saved[str(seed)]
    for key, stage in (("before", "before"), ("after", "gated")):
        expected = np.zeros((8, 6))
        for seed in SEEDS:
            with np.load(OUT / f"{seed}.npz") as d:
                refs = list(d["gated_state"]) + list(d["before_targets"])
                for i, ref in enumerate(refs):
                    probes = d[stage + ("_state" if i < 6 else "_output")]
                    for j, probe in enumerate(probes):
                        expected[i, j] += len(set(ref) & set(probe)) / 30
        np.testing.assert_allclose(matrices[key], expected / len(SEEDS))
    np.testing.assert_allclose(matrices["after"][:6].diagonal(), 1)
    diag = matrices["before"][:6].diagonal()
    np.testing.assert_allclose([diag[:4].mean(), diag[4:].mean()], [0.90, 0.35])
