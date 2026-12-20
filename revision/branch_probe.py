"""Independent single additions, paired by network and input stream."""

import json
from pathlib import Path

import numpy as np

from revision.core import accuracy, build, overlap

SEEDS = (101, 202, 303, 404, 505)


def probe(seed, beta):
    rng = np.random.default_rng(seed + 3000)
    base = {i: tuple(rng.integers(12, size=20).tolist()) for i in range(8)}
    core = build(seed, list(range(12)), list(range(9)), beta=beta)
    core.teach(base, 6, seed + 1000)
    initial = accuracy(core, base, list(base), True)
    checkpoint = core.checkpoint()
    digest = core.fingerprint()
    for m in range(0, 20, 2):
        core.restore(checkpoint)
        assert digest == core.fingerprint()
        tail = rng.integers(12, size=20 - m).tolist()
        tail[0] = (base[0][m] + int(rng.integers(1, 12))) % 12
        seq = base[0][:m] + tuple(tail)
        assert seq not in base.values() and seq[m] != base[0][m]
        for epoch in range(1, 13):
            core.run(seq, 8, True)
            new = core.run(seq)
            if new["prediction"] == 8:
                break
        after = accuracy(core, base, trajectories=True)
        aligned = [overlap(a, b) for a, b in zip(initial["states"][0], new["states"])]
        old = [
            [overlap(a, b) for a, b in zip(initial["states"][i], after["states"][i])]
            for i in base
        ]
        yield {
            "seed": seed,
            "beta": beta,
            "m": m,
            "extension": seq,
            "epochs": epoch,
            "initial": initial["accuracy"],
            "retention": after["accuracy"],
            "acquisition": int(new["prediction"] == 8),
            "ties": new["ties"],
            "aligned": aligned,
            "old": old,
        }


def pair(seed):
    return [row for beta in (0.003, 0) for row in probe(seed, beta)]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = [r for batch in pool.map(pair, SEEDS) for r in batch]
    Path(__file__).with_name("branch_probe.json").write_text(
        json.dumps(rows, separators=(",", ":")) + "\n"
    )
