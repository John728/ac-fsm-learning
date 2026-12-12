"""Meaningful measurement safeguards for the final reviewer audit."""

import itertools

import numpy as np

from revision.audit_report import balanced, dfa_metrics
from revision.reviewer_audit import datasets, target


def test_three_state_target_requires_more_than_the_last_symbol():
    assert target(tuple("ab")) != target(tuple("bb"))
    for a, b in [("ab", "aab"), ("a", "bba"), ("bb", "abb")]:
        assert target(tuple(a)) == target(tuple(b))
        for n in range(4):
            for suffix in itertools.product("ab", repeat=n):
                assert target(tuple(a) + suffix) == target(tuple(b) + suffix)


def test_disjoint_splits_and_nontrivial_last_symbol_baseline():
    train, test, long = datasets()
    assert len(train) == 30 and len(test) == 480
    assert len(set(train + test + long)) == len(train + test + long)
    for histories, expected in [(test, 5 / 6)] + [
        ([s for s in long if len(s) == n], 0.75) for n in [12, 20, 40]
    ]:
        qs = np.array([target(s) for s in histories])
        hits = [(s[-1] == "b") == (q == 2) for s, q in zip(histories, qs)]
        assert np.isclose(balanced(hits, qs == 2), expected)
        assert balanced(qs != 2, qs == 2) == 0.5


def test_decoder_never_fits_the_test_histories():
    # Training populations have no relation to the target. Test caps separate
    # the classes perfectly, but a train-only decoder cannot use that mapping.
    train = [tuple(s) for s in ["a", "ab", "bb"]]
    test = [tuple(s) for s in ["aaa", "aab", "abb"]]

    def row(cap, yes):
        return {
            "state": cap,
            "transition": cap,
            "scores": [0, 1] if yes else [1, 0],
            "prediction": "yes" if yes else "no",
            "ties": 1,
        }

    r = {
        "train": train,
        "unseen": test,
        "history": {
            "50": {
                "train": [row(list(range(30)), target(s) == 2) for s in train],
                "unseen": [
                    row(
                        list(range(100 * target(s), 100 * target(s) + 30)),
                        target(s) == 2,
                    )
                    for s in test
                ],
            }
        },
    }
    m = dfa_metrics(r, 50, "unseen")
    assert m["balanced"] == 1
    assert m["decode"] == 0  # all centroid scores tie


def test_collapsed_caps_do_not_establish_four_suffix_states():
    from revision.audit_report import suffix_machine
    from revision.reviewer_audit import datasets

    _, unseen, long = datasets()
    r = {
        "configuration": {"seed": 1, "name": "collapsed"},
        "unseen": unseen,
        "long": long,
        "history": {
            "50": {
                split: [{"state": list(range(30))} for _ in hs]
                for split, hs in [("unseen", unseen), ("long", long)]
            }
        },
    }
    result = suffix_machine([r])[0]
    assert result["one_cap_per_suffix"]
    assert not result["distinct_four_states"]
    assert result["distinct_caps"] == 1
