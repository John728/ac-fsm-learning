import numpy as np

from revision.core import accuracy, build
from revision.studies import edit_cases, synthetic_stream, tree


def test_tree_topology_and_prefix_count_are_alphabet_matched():
    paths_a, leaves_a, parent_a = tree(32, 2, 11)
    paths_b, leaves_b, parent_b = tree(32, 16, 11)
    assert parent_a == parent_b
    assert len(set(paths_a)) == len(set(paths_b)) == 32
    assert [len(x) for x in paths_a] == [len(x) for x in paths_b]
    assert len(leaves_a) == len(leaves_b)


def test_new_root_symbols_are_actually_new_and_words_unique():
    base, batches, _ = synthetic_stream(101, 6)
    roots = {s[0] for s in base.values()}
    allwords = list(base.values())
    for i, batch in enumerate(batches):
        words = list(batch.values())
        if i in (0, 3, 6, 9):
            assert words[1][0] not in roots
        roots.update(s[0] for s in words)
        allwords.extend(words)
    assert len(allwords) == len(set(allwords)) == 28


def test_edit_distribution_is_macro_normalized():
    cases = edit_cases({"a": (0, 1), "b": (1, 0, 1)}, [0, 1, 2])
    for kind in ("deletion", "insertion", "substitution"):
        for word in ("a", "b"):
            assert np.isclose(
                sum(w for k, lab, s, w in cases if k == kind and lab == word), 0.5
            )


def test_native_wrapper_frozen_probe_preserves_all_weights():
    c = build(1, [0, 1], ["a", "b"], ns=120, n=120, k=6)
    c.teach({"a": (0, 1), "b": (1, 0)}, 2, 4)
    before = c.fingerprint()
    accuracy(c, {"a": (0, 1), "b": (1, 0)})
    assert before == c.fingerprint()


def test_random_core_is_literally_frozen_during_output_teaching():
    c = build(31, [0, 1], ["a", "b"], ns=120, n=120, k=6, beta=0)
    keys = [key for key in c.w if key[1] != "word"]
    original = {key: c.w[key].data.copy() for key in keys}
    path = c.run((0, 1, 0))["states"].copy()
    c.teach({"a": (0, 1, 0), "b": (1, 0, 1)}, 20, 5)
    for key in keys:
        np.testing.assert_array_equal(c.w[key].data, original[key])
    np.testing.assert_array_equal(path, c.run((0, 1, 0))["states"])


def test_allocation_free_normalization_preserves_populations_and_weights():
    from revision.validate_normalization import check

    result = check(120, 240, 6, 12)
    assert result["max_weight_error"] == 0
    assert result["identical_sequences"] == 12
