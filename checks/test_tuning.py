from dataclasses import replace

import numpy as np

from revision.core import build
from revision.tuning import network, profiles, rates, run, set_rates


def small():
    p = dict(profiles()[0], na=120, ns=120, no=120)
    return network(81, [0, 1], ["a", "b"], p, n=120, k=6)


def test_generalized_builder_preserves_original_model_exactly():
    original = build(81, [0, 1], ["a", "b"], ns=120, n=120, k=6)
    generalized = small()
    assert original.fingerprint() == generalized.fingerprint()
    for model in (original, generalized):
        model.teach({"a": (0, 1, 0), "b": (1, 0, 1)}, 4, 90)
    assert original.fingerprint() == generalized.fingerprint()
    for label in original.outputs:
        np.testing.assert_array_equal(
            original.outputs[label], generalized.outputs[label]
        )


def test_rate_change_updates_actual_core_and_readout_rules():
    c = small()
    before = c.fingerprint()
    set_rates(c, 0.001, 0.03)
    assert c.fingerprint() == before
    assert c.net.spec.plasticity.beta == 0.001
    assert all(
        c.net.connections[key].plasticity.beta == 0.03
        for key in c.w
        if key[1] == "word"
    )
    # A one-step fixed-cap update must match direct parameter construction.
    expected = small()
    expected.net.spec = replace(
        expected.net.spec,
        plasticity=c.net.spec.plasticity,
        connections=c.net.spec.connections,
    )
    expected.net.connections = dict(c.net.connections)
    expected.beta = 0.001
    c.run((0, 1, 0), "a", True)
    expected.run((0, 1, 0), "a", True)
    assert c.fingerprint() == expected.fingerprint()
    unchanged = small()
    unchanged.run((0, 1, 0), "a", True)
    assert c.fingerprint() != unchanged.fingerprint()


def test_zero_core_rate_freezes_core_but_allows_output_learning():
    c = small()
    set_rates(c, 0, 0.1)
    before = {key: w.data.copy() for key, w in c.w.items()}
    c.run((0, 1, 0), "a", True)
    for key in c.w:
        if key[1] != "word":
            np.testing.assert_array_equal(c.w[key].data, before[key])
    assert any(
        not np.array_equal(c.w[key].data, before[key])
        for key in c.w
        if key[1] == "word"
    )


def test_schedules_use_one_based_session_and_declared_decay():
    ps = {p["name"]: p for p in profiles()}
    assert rates(ps["core_inverse"], 10) == (0.0001, 0.4)
    np.testing.assert_allclose(rates(ps["joint_inverse"], 4), (0.00025, 0.05))
    np.testing.assert_allclose(rates(ps["joint_geometric"], 2), (0.0008, 0.09))


def test_scaled_caps_and_core_only_stopping_preserve_population_bounds():
    p = dict(
        profiles()[0],
        name="small_check",
        base_core=0.00001,
        core=0.00001,
        ni=600,
        na=600,
        ns=600,
        no=600,
        k=6,
    )
    r = run(
        {
            "profile": p,
            "seed": 81,
            "stream_seed": 91,
            "length": 6,
            "sessions": 1,
            "exposure": "core_stopped",
            "maximum_epochs": 12,
            "noise_trials": 1,
        }
    )
    session = r["sessions"][0]
    assert session["first_strict_acquisition"] is not None
    assert session["core_epochs"] == session["first_strict_acquisition"] < 12
    assert session["epochs"] == 12
    assert session["new"]["strict"] == 1
    assert 0 <= session["original_preservation"] <= 1
    assert 0 <= r["terminal_geometry"]["same"] <= 1


def test_twenty_session_stream_preserves_first_ten_and_continues_new_roots():
    from revision.studies import synthetic_stream
    from revision.tuning_stream import extended_stream

    for length in (6, 20):
        original = synthetic_stream(64001, length, 10)
        base, batches, metadata = extended_stream(64001, length, 20)
        assert (base, batches[:10], metadata[:10]) == original
        sequences = list(base.values()) + [s for b in batches for s in b.values()]
        assert len(sequences) == len(set(sequences)) == 48
        assert [list(batches[s].values())[1][0] for s in range(0, 20, 3)] == list(
            range(12, 19)
        )
