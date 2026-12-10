"""Exposure diagnostic: stop each session on strict acquisition of its new labels.

Motivated by the first fixed-budget stream, not selected using old-label retention.
The AC model, initial graph and input stream are unchanged. Criterion: all new
labels correctly recognized without ties, maximum 12 epochs. Five declared seeds;
41100 is the exploratory stream and the other four are confirmation streams.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from revision.core import accuracy, build, longest, overlap, prefixes
from revision.studies import synthetic_stream

ROOT = Path(__file__).resolve().parents[1]


def run(seed, stream_seed, length):
    start = time.time()
    base, batches, meta = synthetic_stream(stream_seed, length)
    labels = list(base) + [w for batch in batches for w in batch]
    c = build(seed, list(range(16)), labels)
    c.teach(base, 6, seed + 1000)
    pre = accuracy(c, base, list(base), True)
    origin = dict(pre["states"])
    previous = dict(origin)
    seen = dict(base)
    matrix = [
        {
            w: int(c.run(s, candidates=list(base))["prediction"] == w)
            for w, s in base.items()
        }
    ]
    rows = []
    for session, batch in enumerate(batches, 1):
        known = set(prefixes(seen))
        old = dict(seen)
        candidates = list(seen) + list(batch)
        for epoch in range(1, 13):
            order = list(batch)
            np.random.default_rng(seed + session * 100 + epoch - 1).shuffle(order)
            for w in order:
                c.run(batch[w], w, True)
            acquired = accuracy(c, batch, candidates)
            if acquired["strict"] == 1:
                break
        seen.update(batch)
        evaluated = accuracy(c, seen, candidates, True)
        matrix.append(
            {
                w: int(c.run(s, candidates=candidates)["prediction"] == w)
                for w, s in seen.items()
            }
        )
        old_prefix = {
            tuple(old[w][: i + 1]): cap
            for w in old
            for i, cap in enumerate(previous[w])
        }
        reuse = []
        suffix = []
        newwords = []
        for w, seq in batch.items():
            m = longest(seq, known)
            path = evaluated["states"][w]
            reuse.extend(overlap(old_prefix[seq[: i + 1]], path[i]) for i in range(m))
            anchor = max(old, key=lambda w: longest(seq, set(prefixes({w: old[w]}))))
            suffix.extend(
                overlap(previous[anchor][i], path[i])
                for i in range(m, min(len(path), len(previous[anchor])))
            )
            newwords.append({"label": w, "prefix_length": m, "length": len(seq)})
        caps = {
            tuple(s[: i + 1]): evaluated["states"][w][i]
            for w, s in seen.items()
            for i in range(len(s))
        }
        rows.append(
            {
                "session": session,
                "epochs": epoch,
                "old": accuracy(c, old, candidates),
                "new": accuracy(c, batch, candidates),
                "all": {
                    k: v for k, v in evaluated.items() if k not in ("states", "arcs")
                },
                "original_preservation": float(
                    np.mean(
                        [
                            overlap(cap, evaluated["states"][w][i])
                            for w in old
                            for i, cap in enumerate(origin[w])
                        ]
                    )
                ),
                "previous_preservation": float(
                    np.mean(
                        [
                            overlap(cap, evaluated["states"][w][i])
                            for w in old
                            for i, cap in enumerate(previous[w])
                        ]
                    )
                ),
                "prefix_reuse": float(np.mean(reuse)) if reuse else None,
                "suffix_overlap": float(np.mean(suffix)) if suffix else None,
                "prefix_count": len(caps),
                "distinct_states": len({tuple(v) for v in caps.values()}),
                "new_words": newwords,
            }
        )
        for w in batch:
            origin[w] = evaluated["states"][w].copy()
        previous = dict(evaluated["states"])
    cfg = {
        "study": "continual",
        "control": "acquisition_stopped",
        "seed": seed,
        "stream_seed": stream_seed,
        "length": length,
        "maximum_epochs": 12,
    }
    result = {
        "configuration": cfg,
        "base": {k: v for k, v in pre.items() if k not in ("states", "arcs")},
        "sessions": rows,
        "schedule": meta,
        "accuracy_matrix": matrix,
        "sequences": {w: list(s) for w, s in seen.items()},
        "seconds": time.time() - start,
        "code_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(__file__).with_name("core.py"),
                Path(__file__).with_name("studies.py"),
            ]
        },
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int)
    p.add_argument("--stream-seed", type=int)
    p.add_argument("--length", type=int)
    a = p.parse_args()
    if a.seed:
        r = run(a.seed, a.stream_seed, a.length)
        name = f"continual_stopped_{a.seed}_{a.length}.json"
        out = ROOT / "revision/results" / name
        out.write_text(json.dumps(r, indent=2) + "\n")
        print(name, round(r["seconds"]), flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor

        def job(v):
            seed, stream, length = v
            out = ROOT / f"revision/results/continual_stopped_{seed}_{length}.json"
            from revision.storage import get

            cfg = {
                "study": "continual",
                "control": "acquisition_stopped",
                "seed": seed,
                "stream_seed": stream,
                "length": length,
                "maximum_epochs": 12,
            }
            if out.exists() or get(cfg) is not None:
                return
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "revision.followup",
                    "--seed",
                    str(seed),
                    "--stream-seed",
                    str(stream),
                    "--length",
                    str(length),
                ],
                check=True,
                env=os.environ.copy(),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(
                pool.map(
                    job,
                    [
                        (s, t, l)
                        for s, t in zip(
                            (41100, 41200, 41300, 41400, 41500),
                            (101, 202, 303, 404, 505),
                        )
                        for l in (6, 20)
                    ],
                )
            )
