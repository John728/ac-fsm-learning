"""A locked post-base rate comparison on the paper's original phoneme vocabulary."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from revision.core import overlap
from revision.positive_normalization import install
from revision.tuning import (
    OUT,
    ROOT,
    evaluate,
    key,
    mean_scores,
    network,
    noisy,
    profiles,
    rates,
    set_rates,
)

CACHE = OUT / "lexical_checkpoints"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def configurations():
    p = profiles()[0]
    ps = [
        dict(p, name="lexical_original"),
        dict(p, name="lexical_post_base_inverse", core=0.0001, schedule="inverse_core"),
        dict(p, name="lexical_frozen_random", base_core=0, core=0),
    ]
    return [
        {"profile": p, "seed": s, "stream_seed": t, "noise_trials": 10}
        for p in ps
        for s, t in zip(range(55001, 55006), range(65001, 65006))
    ]


def moderate_configurations():
    p = profiles()[0]
    choices = [
        dict(p, name="lexical_moderate_original"),
        dict(p, name="lexical_moderate_core_1e-3", core=0.001),
    ]
    return [
        {"profile": p, "seed": s, "stream_seed": t, "noise_trials": 10}
        for p in choices
        for s, t in zip(range(56001, 56006), range(66001, 66006))
    ]


def run(cfg):
    start = time.time()
    install()
    lex = json.loads((ROOT / "artifacts/lexicon.json").read_text())
    base = {w: tuple(lex["pronunciations"][w]) for w in lex["base_words"]}
    additions = {w: tuple(lex["pronunciations"][w]) for w in lex["extension_words"]}
    allseq = base | additions
    alphabet = sorted({x for s in allseq.values() for x in s})
    c = network(cfg["seed"], alphabet, list(allseq), cfg["profile"])
    c.teach(base, 25, cfg["seed"] + 1000)
    before, initial, _ = evaluate(c, base, list(base))
    base_weights = c.fingerprint()
    initial_noise = noisy(c, base, list(base), cfg["noise_trials"])
    assert c.fingerprint() == base_weights
    seen = base.copy()
    origin = {w: v.copy() for w, v in initial.items()}
    rows = []
    matrix = [before]
    order = list(additions)
    np.random.default_rng(cfg["stream_seed"]).shuffle(order)
    for session, word in enumerate(order, 1):
        beta, out = rates(cfg["profile"], session)
        set_rates(c, beta, out)
        c.teach({word: additions[word]}, 20, cfg["seed"] + 2000 + session)
        old = list(seen)
        seen[word] = additions[word]
        labels = list(seen)
        digest = c.fingerprint()
        measured, states, _ = evaluate(c, seen, labels)
        assert digest == c.fingerprint()
        rows.append(
            {
                "session": session,
                "word": word,
                "core_rate": beta,
                "output_rate": out,
                "epochs": 20,
                "old": mean_scores(measured, old),
                "base": mean_scores(measured, list(base)),
                "new": mean_scores(measured, [word]),
                "all": mean_scores(measured, labels),
                "original_preservation": float(
                    np.mean(
                        [
                            overlap(cap, states[w][i])
                            for w in old
                            for i, cap in enumerate(origin[w])
                        ]
                    )
                ),
            }
        )
        origin[word] = states[word].copy()
        matrix.append(measured)
        print(
            cfg["profile"]["name"],
            cfg["seed"],
            session,
            "base",
            rows[-1]["base"]["strict"],
            flush=True,
        )
    digest = c.fingerprint()
    final_noise = noisy(c, seen, list(seen), cfg["noise_trials"])
    assert c.fingerprint() == digest
    return {
        "configuration": cfg,
        "base": mean_scores(before, list(base)),
        "initial_noise": initial_noise,
        "base_weight_fingerprint": base_weights,
        "sessions": rows,
        "accuracy_matrix": matrix,
        "final_noise": final_noise,
        "base_labels": list(base),
        "extension_labels": list(additions),
        "order": order,
        "sequences": {w: list(s) for w, s in seen.items()},
        "seconds": time.time() - start,
        "source_sha256": SOURCE_SHA256,
    }


def load():
    path = OUT / "lexical_runs.json.gz"
    rows = {}
    if path.exists():
        with gzip.open(path, "rt") as f:
            for r in json.load(f)["runs"]:
                rows[key(r["configuration"])] = r
    for p in CACHE.glob("*.json"):
        r = json.loads(p.read_text())
        rows[key(r["configuration"])] = r
    return list(rows.values())


def pack():
    rows = sorted(load(), key=lambda r: key(r["configuration"]))
    assert {key(c) for c in configurations() + moderate_configurations()} == {
        key(r["configuration"]) for r in rows
    }
    content = (
        json.dumps(
            {
                "schema_version": 1,
                "description": "Every original-vocabulary post-base rate comparison",
                "runs": rows,
            },
            separators=(",", ":"),
        )
        + "\n"
    ).encode()
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as f:
        f.write(content)
    path = OUT / "lexical_runs.json.gz"
    path.write_bytes(buffer.getvalue())
    with gzip.open(path, "rt") as f:
        assert json.load(f)["runs"] == rows
    for p in CACHE.glob("*.json"):
        p.unlink()
    print("Packed lexical runs:", len(rows), path.stat().st_size, "bytes")


def campaign(workers, moderate=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "output/lexical_tuning_logs"
    logs.mkdir(parents=True, exist_ok=True)
    done = {key(r["configuration"]) for r in load()}

    def job(cfg):
        name = key(cfg)
        if name in done:
            return
        with (logs / (name + ".log")).open("w") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "revision.lexical_tuning",
                    "--worker",
                    json.dumps(cfg),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
                check=True,
            )
        print("DONE lexical", cfg["profile"]["name"], cfg["seed"], flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job, moderate_configurations() if moderate else configurations()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--moderate", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.pack:
        pack()
    elif args.worker:
        cfg = json.loads(args.worker)
        CACHE.mkdir(parents=True, exist_ok=True)
        p = CACHE / (key(cfg) + ".json")
        if not p.exists():
            r = run(cfg)
            temp = p.with_suffix(".tmp")
            temp.write_text(json.dumps(r, indent=2) + "\n")
            temp.replace(p)
    else:
        configs = moderate_configurations() if args.moderate else configurations()
        plan = OUT / (
            "lexical_moderate_plan.json" if args.moderate else "lexical_plan.json"
        )
        if not plan.exists():
            plan.write_text(json.dumps(configs, indent=2) + "\n")
        else:
            assert json.loads(plan.read_text()) == configs
        campaign(args.workers, args.moderate)
