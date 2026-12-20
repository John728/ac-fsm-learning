"""Measure campus without assigning histories to predetermined State assemblies."""

import json
from pathlib import Path

import numpy as np

from revision.core import build, longest, overlap, prefixes

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(41100, 41600, 100)
LEX = json.loads((ROOT / "artifacts/lexicon.json").read_text())
WORDS = {w: tuple(v) for w, v in LEX["pronunciations"].items()}
BASE = {w: WORDS[w] for w in LEX["base_words"]}
EXT = {w: WORDS[w] for w in LEX["extension_words"]}
SEQ = WORDS["campus"]
ABC = sorted({p for seq in WORDS.values() for p in seq})
OUT = ROOT / "revision/results/campus_audit"
KNOWN = prefixes(BASE)
assert SEQ[:4] == BASE["camp"] and longest(SEQ, KNOWN) == 4


def trial(seed):
    c = build(seed, ABC, list(WORDS))
    c.teach(BASE, 25, seed + 1000)
    snapshot = c.checkpoint()
    start = c.fingerprint()
    rng = np.random.default_rng(seed + 110000)
    noise = []
    for _ in range(50):
        draws = []
        for token in SEQ:
            active = c.symbols[token]
            others = np.setdiff1d(np.arange(2000), active)
            draws.append(
                np.sort(
                    np.r_[
                        rng.permutation(active)[6:],
                        rng.choice(others, 6, replace=False),
                    ]
                )
            )
        noise.append(draws)

    def probe():
        raw = [c.run(SEQ[:i]) for i in range(1, 7)]
        states = np.array([r["states"][-1] for r in raw])
        assert np.array_equal(states, raw[-1]["states"])
        return states, raw[-1]["arcs"].copy(), np.array([r["active"] for r in raw])

    anchor, arcs, _ = probe()

    def mass(src, tgt, x, y):
        return float(c.w[src, tgt][x][:, y].sum() / 30)

    def record():
        digest = c.fingerprint()
        states, trans, output = probe()
        path_mass = [
            [
                mass("symbol", "transition", c.symbols[SEQ[i]], arcs[i]),
                mass("state", "transition", anchor[i - 1], arcs[i]),
                mass("transition", "state", arcs[i], anchor[i]),
                mass("state", "state", anchor[i - 1], anchor[i]),
            ]
            for i in [4, 5]
        ]

        def end(seq):
            return c.run(seq)["states"][-1]

        old = np.array([end(q) for q in KNOWN])
        alt = np.array(
            [[end(SEQ[:i] + (t,)) for t in ABC if t != SEQ[i]] for i in (4, 5)]
        )
        context = np.array(
            [
                [end(seq + SEQ[4 : i + 1]) for w, seq in BASE.items() if w != "camp"]
                for i in (4, 5)
            ]
        )
        noisy = [c.run(SEQ, clamps=x) for x in noise]
        result = {
            "state": states,
            "transition": trans,
            "output": output,
            "old": old,
            "alt": alt,
            "context": context,
            "input_mass": path_mass,
            "noisy_states": np.array([r["states"][-2:] for r in noisy]),
            "noisy_correct": [
                r["prediction"] == "campus" and r["ties"] == 1 for r in noisy
            ],
            "targets": np.array([c.outputs[w] for w in ("camp", "campus")]),
        }
        assert digest == c.fingerprint()
        return result

    records = {"before": record()}
    print(seed, "base complete", flush=True)
    for mode in ["single", "readout", "batch", "gated"]:
        c.restore(snapshot)
        assert c.fingerprint() == start
        batch = EXT if mode in ("batch", "gated") else {"campus": SEQ}
        gates = {
            w: longest(q, KNOWN)
            if mode == "gated"
            else len(q)
            if mode == "readout"
            else 0
            for w, q in batch.items()
        }
        c.teach(batch, 20, seed + 2000, gates)
        records[mode] = record()
        print(
            seed,
            mode,
            [round(30 * overlap(a, b)) for a, b in zip(anchor, records[mode]["state"])],
            flush=True,
        )
    assert np.array_equal(records["before"]["state"], anchor)
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUT / f"{seed}.npz",
        **{f"{mode}_{k}": v for mode, row in records.items() for k, v in row.items()},
    )


if __name__ == "__main__":
    import sys

    for seed in map(int, sys.argv[1:]) if sys.argv[1:] else SEEDS:
        trial(seed)
