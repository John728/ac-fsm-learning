import json

import numpy as np

from revision.manuscript import NAMES, ROOT, branch_data, export, streams


def test_matched_branch_probes():
    rows = json.loads((ROOT / "revision/branch_probe.json").read_text())
    keyed = {(r["seed"], r["beta"], r["m"]): r for r in rows}
    assert len(keyed) == len(rows) == 100
    for seed in (101, 202, 303, 404, 505):
        base = np.random.default_rng(seed + 3000).integers(12, size=(8, 20))
        for m in range(0, 20, 2):
            plastic = keyed[seed, 0.003, m]
            frozen = keyed[seed, 0, m]
            assert plastic["extension"] == frozen["extension"]
            assert np.flatnonzero(base[0] != plastic["extension"])[0] == m
            assert np.all(np.array(frozen["old"]) == 1)
            assert all(x == 1 for x in frozen["aligned"][:m])
            for row in (plastic, frozen):
                assert np.shape(row["old"]) == (8, 20)
                assert len(row["aligned"]) == 20
                assert row["epochs"] <= 12
    groups = branch_data()
    for beta, points in groups.items():
        for point in points:
            m = point["m"]
            assert (point["prefix"] is None) == (m == 0)
            prefix = point["prefix"][0] if m else 0
            full = np.mean(
                [r["aligned"] for r in rows if r["beta"] == beta and r["m"] == m]
            )
            assert np.isclose(full, (m * prefix + (20 - m) * point["suffix"][0]) / 20)


def test_serial_pairs():
    runs = streams()
    for control in ("learned", "random"):
        selected = [r for r in runs if r["configuration"]["control"] == control]
        assert len(selected) == 5
        assert all(len(r["sessions"]) == 10 for r in selected)
    for seed in {r["configuration"]["seed"] for r in runs}:
        a, b = [r for r in runs if r["configuration"]["seed"] == seed]
        assert a["sequences"] == b["sequences"]


def test_pdf_exports(tmp_path):
    for index, name in enumerate(NAMES, 1):
        path = export(index, tmp_path)
        assert path.name == name + ".pdf"
        assert path.read_bytes().startswith(b"%PDF-")
        assert b"/Subtype /Image" not in path.read_bytes()


def test_schedule_panel():
    from revision.manuscript import schedule_scores

    scores = schedule_scores()
    assert all(x.shape == (5, 11) for x in scores.values())
    np.testing.assert_array_equal(
        scores["core_1e-4"][:, 0], scores["core_1e-4_inverse"][:, 0]
    )
    for key, hits in [
        ("baseline", 55),
        ("core_1e-4", 88),
        ("core_1e-4_inverse", 127),
        ("frozen_random", 140),
    ]:
        assert np.isclose(scores[key][:, -1].mean(), hits / 140)


def test_same_three_panel_layout():
    import matplotlib.pyplot as plt

    from revision.manuscript import STYLE, capacity, extension

    data = json.loads((ROOT / "artifacts/published_summary.json").read_text())
    with plt.rc_context(STYLE):
        ref = capacity(data["capacity"])
        revised = extension()
        try:
            np.testing.assert_allclose(ref.get_size_inches(), revised.get_size_inches())
            assert len(ref.axes) == len(revised.axes) == 3
            for a, b in zip(ref.axes, revised.axes):
                np.testing.assert_allclose(
                    a.get_position().bounds, b.get_position().bounds
                )
                assert a.title.get_size() == b.title.get_size()
                assert a.xaxis.label.get_size() == b.xaxis.label.get_size()
                assert a.yaxis.label.get_size() == b.yaxis.label.get_size()
                legend = b.get_legend()
                assert not legend.get_frame_on()
                assert legend.get_bbox_to_anchor().y0 < b.bbox.y0
                assert (
                    legend.get_texts()[0].get_size()
                    == a.get_legend().get_texts()[0].get_size()
                )
        finally:
            plt.close(ref)
            plt.close(revised)
