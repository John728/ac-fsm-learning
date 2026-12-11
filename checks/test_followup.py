"""Structural and supervision checks for the new scientific diagnostics."""

import numpy as np

from revision.core import build
from revision.joint_followup import (
    automaton_sets,
    label,
    lexical_choices,
    population_summary,
    probe_automaton,
    state,
)
from revision.positive_normalization import install


def test_equivalent_histories_have_equivalent_continuations():
    pairs = {
        "last_symbol": [("a", "ba"), ("ab", "bb")],
        "parity": [("ab", "ba"), ("aa", "bb")],
        "mod3": [("aaa", "bbb"), ("aab", "aba")],
    }
    for task, examples in pairs.items():
        for a, b in examples:
            assert a != b and state(task, a) == state(task, b)
            for suffix in ("", "a", "b", "aba", "aaab"):
                assert label(task, a + suffix) == label(task, b + suffix)
    assert label("parity", "a") != label("parity", "aa")
    assert [state("mod3", "a" * i) for i in range(1, 7)] == [1, 2, 0, 1, 2, 0]


def test_split_and_long_state_balance():
    for task in ("last_symbol", "parity", "mod3"):
        train, test, long = automaton_sets(task)
        assert len(train) == 30 and len(test) == 480
        assert len(set(train + test + long)) == len(train + test + long)
        for length in (12, 20, 40):
            qs = [state(task, s) for s in long if len(s) == length]
            assert set(qs) == set(range(3 if task == "mod3" else 2))
            assert all(qs.count(q) == 24 for q in set(qs))


def test_collapse_is_not_state_recovery():
    histories = [tuple(s) for s in ["aaa", "aba", "baa", "bba"]]
    caps = np.tile(np.arange(30), (4, 1))
    r = population_summary("parity", histories, caps)
    assert r["equivalent"] == r["inequivalent"] == 1
    assert r["exact_equivalent"] == r["exact_inequivalent"] == 1


def test_probe_is_frozen_and_uses_terminal_labels_only():
    install()
    c = build(302, ["a", "b"], ["no", "yes"], ns=100, n=100, k=5)
    digest = c.fingerprint()
    train, test, long = automaton_sets("parity")
    # Small but class-complete subsets suffice for this frozen-measurement check.
    r = probe_automaton(c, "parity", train, test[:2], long)
    assert c.fingerprint() == digest
    assert set(c.outputs) == {"no", "yes"}
    assert len(r["loop_caps"]) == 20


def test_no_learning_rate_search_changes_the_base_protocol():
    choices = lexical_choices()
    assert len(choices) == len({p["name"] for p in choices}) == 17
    assert {p["schedule"] for p in choices} == {"constant", "sqrt"}


def test_mod_three_binary_balance_does_not_reward_constant_rejection():
    from revision.followup_report import binary_balanced

    constant_reject = {
        "per_state": {
            "0": {"strict": 0, "count": 2},
            "1": {"strict": 1, "count": 4},
            "2": {"strict": 1, "count": 1},
        }
    }
    assert binary_balanced("mod3", constant_reject) == 0.5
    unequal_reject_states = {
        "per_state": {
            "0": {"strict": 1, "count": 2},
            "1": {"strict": 1, "count": 3},
            "2": {"strict": 0, "count": 1},
        }
    }
    assert binary_balanced("mod3", unequal_reject_states) == 0.875


def test_terminal_target_cannot_change_recurrent_learning():
    install()
    a = build(303, ["a", "b"], ["no", "yes"], ns=100, n=100, k=5)
    b = build(303, ["a", "b"], ["no", "yes"], ns=100, n=100, k=5)
    for seq in [("a",), ("b",), ("a", "b"), ("a", "a")] * 3:
        a.run(seq, "yes", True)
        b.run(seq, "no", True)
    for edge in [
        ("symbol", "transition"),
        ("state", "transition"),
        ("transition", "state"),
        ("state", "state"),
    ]:
        assert np.array_equal(a.w[edge].data, b.w[edge].data)
    assert np.array_equal(
        a.run(("a", "b", "a"))["states"], b.run(("a", "b", "a"))["states"]
    )
    assert not np.array_equal(a.w[("state", "word")].data, b.w[("state", "word")].data)


def test_last_symbol_convergence_is_compared_with_different_states():
    from revision.followup_report import last_symbol_populations

    histories = [list(s) for s in ["aa", "ba", "ab", "bb"]]
    caps = [
        list(range(30)),
        list(range(30)),
        list(range(100, 130)),
        list(range(100, 130)),
    ]
    result = last_symbol_populations(
        [
            {
                "configuration": {
                    "task": "r31",
                    "automaton": "last_symbol",
                    "name": "original",
                },
                "unseen": histories,
                "history": {"50": {"unseen_caps": caps}},
            }
        ]
    )[0]
    assert result["equivalent"]["mean"] == 1
    assert result["inequivalent"]["mean"] == 0
    assert result["exact_equivalent"]["mean"] == 1
