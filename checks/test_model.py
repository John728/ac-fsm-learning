"""Checks that protect the scientific protocol rather than target accuracies."""

import json
from pathlib import Path

import numpy as np

from experiments import capacity_run, continual_run
from model import (
    Parameters,
    build_network,
    corrupt,
    evaluate,
    prefixes,
    present,
    train_epochs,
    weight_hash,
)


def test_frozen_evaluation_does_not_change_weights():
    p = Parameters(n=80, k=4)
    sequences = {"a": (0, 1), "b": (1, 0)}
    net, symbols, outputs = build_network(1, [0, 1], list(sequences), p)
    train_epochs(net, symbols, outputs, sequences, 2, 2)
    before = weight_hash(net)
    first = evaluate(net, symbols, outputs, sequences)
    second = evaluate(net, symbols, outputs, sequences)
    assert before == weight_hash(net)
    for label in sequences:
        np.testing.assert_array_equal(
            first["trajectories"][label], second["trajectories"][label]
        )
    assert all(key[0] != "word" for key in net.weights)


def test_input_corruption_replaces_exactly_requested_count():
    p = Parameters(n=80, k=10)
    _, symbols, _ = build_network(1, [0, 1], ["a"], p)
    for competitor in (None, symbols[1]):
        result = corrupt(symbols[0], 0.4, np.random.default_rng(9), p.n, competitor)
        assert len(result.indices) == 10
        assert len(np.intersect1d(result.indices, symbols[0].indices)) == 6


def test_terminal_supervision_cannot_change_core_weights():
    p = Parameters(n=80, k=4)
    net, symbols, outputs = build_network(1, [0, 1], ["a", "b"], p)
    present(net, symbols, outputs, (0, 1))
    keys = [key for key in net.weights if key[1] != "word"]
    before = {key: net.weights[key].data.copy() for key in keys}
    net.step(
        targets=("word",),
        forced_activations={"word": outputs["a"]},
        plasticity=True,
        normalize=True,
    )
    for key in keys:
        np.testing.assert_array_equal(before[key], net.weights[key].data)


def test_recovered_lexicon_counts_match_recorded_prefixes():
    root = Path(__file__).resolve().parents[1]
    lexicon = json.loads((root / "artifacts/lexicon.json").read_text())
    base = {w: lexicon["pronunciations"][w] for w in lexicon["base_words"]}
    all_sequences = lexicon["pronunciations"]
    assert len(prefixes(base)) == 51
    assert len(prefixes(all_sequences)) == 63
    manifest = json.loads(
        (root / "artifacts/populations/manifest_41100.json").read_text()
    )
    assert set(prefixes(all_sequences)) == {tuple(s) for s in manifest["prefixes"]}


def test_synthetic_protocols_execute_and_report_finite_metrics():
    p = Parameters(n=100, k=3)
    result = capacity_run(8, 2, 11, 101, p, epochs=2)
    assert 0 <= result["state_accuracy"] <= 1
    assert np.isfinite(result["margin"])
    rows = continual_run(
        101,
        [0, 0.5],
        p,
        length=4,
        base_count=2,
        alphabet=3,
        base_epochs=1,
        max_extension_epochs=2,
    )
    assert len(rows) == 2
    assert all(not row["gated"] for row in rows)
    assert all(0 <= row["reuse"] <= 1 for row in rows)
