"""Literal nested phoneme extension requested by R4.10; original AC operations."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from revision.core import overlap
from revision.positive_normalization import install
from revision.reviewer_audit import CACHE, OUT, ROOT, SOURCES
from revision.tuning import evaluate, network, noisy, profiles, set_rates

CONFIGS = [
    {"task": "chain", "seed": s, "noise_trials": 10} for s in range(62001, 62006)
]
SOURCE = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"


def worker(cfg):
    install()
    start = time.time()
    lex = json.loads((ROOT / "artifacts/lexicon.json").read_text())
    base = {w: tuple(lex["pronunciations"][w]) for w in lex["base_words"]}
    allseq = {w: tuple(s) for w, s in lex["pronunciations"].items()}
    allseq["campuses"] = ("K", "AE", "M", "P", "AH", "S", "IH", "Z")
    assert allseq["campuses"][: len(allseq["campus"])] == allseq["campus"]
    c = network(
        cfg["seed"],
        sorted({x for s in allseq.values() for x in s}),
        list(base) + lex["extension_words"] + ["campuses"],
        profiles()[0],
    )
    c.teach(base, 25, cfg["seed"] + 1000)
    snapshot = c.checkpoint()
    digest = c.fingerprint()
    initial = evaluate(c, base, list(base))[0]
    result = []
    for name, beta in [("original", 0.003), ("reduced", 0.001), ("freeze_learned", 0)]:
        c.restore(snapshot)
        assert c.fingerprint() == digest
        set_rates(c, beta, 0.4)
        seen = base.copy()
        rows = []
        matrix = [initial]
        for session, (parent, word) in enumerate(
            [("camp", "campus"), ("campus", "campuses")], 1
        ):
            seq = allseq[word]
            m = len(allseq[parent])
            pre = c.run(seq)
            parent_pre = c.run(allseq[parent])
            c.teach({word: seq}, 20, cfg["seed"] + 2000 + session)
            seen[word] = seq
            measured, _, _ = evaluate(c, seen, list(seen))
            matrix.append(measured)
            post = c.run(seq)
            parent_post = c.run(allseq[parent])
            pops = {}
            for area, field in [("state", "states"), ("transition", "arcs")]:
                pops[area] = {
                    "prefix_reuse": float(
                        np.mean(
                            [
                                overlap(a, b)
                                for a, b in zip(parent_pre[field], post[field][:m])
                            ]
                        )
                    ),
                    "suffix_prepost": float(
                        np.mean(
                            [
                                overlap(a, b)
                                for a, b in zip(pre[field][m:], post[field][m:])
                            ]
                        )
                    ),
                    "parent_preservation": float(
                        np.mean(
                            [
                                overlap(a, b)
                                for a, b in zip(parent_pre[field], parent_post[field])
                            ]
                        )
                    ),
                    "pre": pre[field].tolist(),
                    "post": post[field].tolist(),
                    "parent_pre": parent_pre[field].tolist(),
                    "parent_post": parent_post[field].tolist(),
                }
            rows.append(
                {
                    "word": word,
                    "parent": parent,
                    "prefix_length": m,
                    "suffix_length": len(seq) - m,
                    "populations": pops,
                }
            )
        fingerprint = c.fingerprint()
        noise = noisy(c, seen, list(seen), cfg["noise_trials"])
        assert c.fingerprint() == fingerprint
        result.append(
            {
                "name": name,
                "base_labels": list(base),
                "base_fingerprint": digest,
                "sessions": rows,
                "accuracy_matrix": matrix,
                "final_noise": noise,
            }
        )
    sources = dict(SOURCES)
    sources["revision/audit_chain.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return {
        "configuration": cfg,
        "conditions": result,
        "sequences": {w: list(s) for w, s in allseq.items()},
        "pronunciation_source": SOURCE,
        "seconds": time.time() - start,
        "source_sha256": sources,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.seed:
        r = worker(next(c for c in CONFIGS if c["seed"] == a.seed))
        (CACHE / f"chain_{a.seed}.json").write_text(
            json.dumps(r, separators=(",", ":"))
        )
    else:
        plan = OUT / "chain_plan.json"
        if plan.exists():
            assert json.loads(plan.read_text()) == CONFIGS
        else:
            plan.write_text(json.dumps(CONFIGS, indent=2) + "\n")

        def job(c):
            if not (CACHE / f"chain_{c['seed']}.json").exists():
                with (ROOT / "output" / f"audit_chain_{c['seed']}.log").open("w") as f:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "revision.audit_chain",
                            "--seed",
                            str(c["seed"]),
                        ],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            print("DONE chain", c["seed"], flush=True)

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(job, CONFIGS))
        rows = [
            json.loads((CACHE / f"chain_{c['seed']}.json").read_text()) for c in CONFIGS
        ]
        import gzip

        (OUT / "chain_runs.json.gz").write_bytes(
            gzip.compress(
                json.dumps({"runs": rows}, separators=(",", ":")).encode(), mtime=0
            )
        )
