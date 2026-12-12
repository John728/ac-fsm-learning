"""Small, prospectively fixed checks for the final reviewer audit."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from revision import joint_followup as prior
from revision.positive_normalization import install
from revision.studies import capacity
from revision.tuning import (
    evaluate,
    key,
    mean_scores,
    network,
    noisy,
    profiles,
    set_rates,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision/audit_results"
CACHE = ROOT / "output/audit_checkpoints"
SOURCES = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [
        Path(__file__),
        ROOT / "revision/core.py",
        ROOT / "revision/studies.py",
        ROOT / "revision/tuning.py",
        ROOT / "revision/joint_followup.py",
        ROOT / "revision/positive_normalization.py",
        ROOT / "revision/normalization_divide.py",
        ROOT / "revision/normalize_positive.c",
    ]
}
PROFILES = [
    ("original", 0.003, 0.4),
    ("reduced", 0.001, 0.4),
    ("freeze_learned", 0, 0.4),
    ("lower_output", 0.003, 0.1),
]


def configs():
    original = json.loads(
        gzip.decompress((ROOT / "revision/results/runs.json.gz").read_bytes())
    )["runs"]
    caps = [
        dict(r["configuration"], beta=0.0001)
        for r in original
        if r["configuration"]["study"] == "capacity"
        and r["configuration"]["q"] == 64
        and r["configuration"]["alphabet"] == 8
        and r["configuration"]["ns"] == 2000
        and r["configuration"]["beta"] == 0.003
    ]
    assert len(caps) == 5
    return (
        [
            {
                "task": "lexical_group",
                "seed": s,
                "order_seed": s + 10000,
                "noise_trials": 10,
            }
            for s in range(60001, 60006)
        ]
        + [dict(task="capacity", **c) for c in caps]
        + [
            {"task": "ends_ab", "seed": s, "name": name, "core_rate": b, "epochs": 50}
            for s in range(61001, 61006)
            for name, b in [
                ("original", 0.003),
                ("reduced", 0.0001),
                ("frozen_random", 0),
            ]
        ]
    )


def lexical_group(cfg):
    lex = json.loads((ROOT / "artifacts/lexicon.json").read_text())
    base = {w: tuple(lex["pronunciations"][w]) for w in lex["base_words"]}
    adds = {w: tuple(lex["pronunciations"][w]) for w in lex["extension_words"]}
    allseq = base | adds
    c = network(
        cfg["seed"],
        sorted({x for s in allseq.values() for x in s}),
        list(allseq),
        profiles()[0],
    )
    c.teach(base, 25, cfg["seed"] + 1000)
    snapshot = c.checkpoint()
    origin = evaluate(c, base, list(base))[0]
    initial_digest = c.fingerprint()
    order = list(adds)
    np.random.default_rng(cfg["order_seed"]).shuffle(order)
    results = []
    for name, beta, output in PROFILES:
        c.restore(snapshot)
        assert c.fingerprint() == initial_digest
        set_rates(c, beta, output)
        core_digest = hashlib.sha256(
            b"".join(c.w[k].data.tobytes() for k in c.w if k[1] != "word")
        ).hexdigest()
        seen = base.copy()
        matrix = [origin]
        rows = []
        for session, w in enumerate(order, 1):
            c.teach({w: adds[w]}, 20, cfg["seed"] + 2000 + session)
            seen[w] = adds[w]
            digest = c.fingerprint()
            measured, _, _ = evaluate(c, seen, list(seen))
            assert c.fingerprint() == digest
            matrix.append(measured)
            rows.append(
                {
                    "session": session,
                    "word": w,
                    "base": mean_scores(measured, list(base)),
                    "new": mean_scores(measured, order[:session]),
                }
            )
        digest = c.fingerprint()
        noise = noisy(c, seen, list(seen), cfg["noise_trials"])
        assert c.fingerprint() == digest
        unchanged = (
            core_digest
            == hashlib.sha256(
                b"".join(c.w[k].data.tobytes() for k in c.w if k[1] != "word")
            ).hexdigest()
        )
        if beta == 0:
            assert unchanged
        results.append(
            {
                "name": name,
                "core_rate": beta,
                "output_rate": output,
                "base_fingerprint": initial_digest,
                "core_unchanged": unchanged,
                "sessions": rows,
                "accuracy_matrix": matrix,
                "final_noise": noise,
                "base_labels": list(base),
                "extension_labels": list(adds),
                "order": order,
            }
        )
    return {"configuration": cfg, "conditions": results}


def target(seq):
    if seq[-1] == "a":
        return 1
    return 2 if len(seq) > 1 and seq[-2:] == ("a", "b") else 0


def datasets():
    train, test = prior.strings(1, 4), prior.strings(5, 8)
    rng = np.random.default_rng(78000)
    long = []
    for length in (12, 20, 40):
        for q in range(3):
            chosen = set()
            while len(chosen) < 24:
                s = tuple(rng.choice(["a", "b"], size=length))
                if target(s) == q:
                    chosen.add(s)
            long += sorted(chosen)
    return train, test, long


def record(c, histories):
    rows = []
    for seq in histories:
        r = c.run(seq, candidates=["no", "yes"])
        rows.append(
            {
                "state": r["states"][-1].tolist(),
                "transition": r["arcs"][-1].tolist(),
                "scores": r["scores"].tolist(),
                "prediction": r["prediction"],
                "ties": r["ties"],
            }
        )
    return rows


def ends_ab(cfg):
    train, test, long = datasets()
    p = dict(profiles()[0], base_core=cfg["core_rate"])
    c = network(cfg["seed"], ["a", "b"], ["no", "yes"], p)
    rng = np.random.default_rng(cfg["seed"] + 1000)
    history = {}
    for epoch in range(cfg["epochs"] + 1):
        if epoch:
            for i in rng.permutation(len(train)):
                seq = train[i]
                c.run(seq, "yes" if target(seq) == 2 else "no", True)
        if epoch in (0, 10, 50):
            digest = c.fingerprint()
            history[str(epoch)] = {
                name: record(c, hs)
                for name, hs in [("train", train), ("unseen", test), ("long", long)]
            }
            assert digest == c.fingerprint()
    return {
        "configuration": cfg,
        "train": train,
        "unseen": test,
        "long": long,
        "history": history,
    }


def load():
    p = OUT / "runs.json.gz"
    return json.load(gzip.open(p, "rt"))["runs"] if p.exists() else []


def worker(cfg):
    install()
    start = time.time()
    if cfg["task"] == "lexical_group":
        r = lexical_group(cfg)
    elif cfg["task"] == "capacity":
        r = capacity(cfg)
    else:
        r = ends_ab(cfg)
    r.update(seconds=time.time() - start, source_sha256=SOURCES)
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / (key(cfg) + ".json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, separators=(",", ":")))
    tmp.replace(p)


def campaign(workers=8):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    plan = configs()
    p = OUT / "plan.json"
    if p.exists():
        assert json.loads(p.read_text()) == plan
    else:
        p.write_text(json.dumps(plan, indent=2) + "\n")

    def job(cfg):
        k = key(cfg)
        if (CACHE / (k + ".json")).exists():
            return
        log = ROOT / "output" / ("audit_" + k + ".log")
        with log.open("w") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "revision.reviewer_audit",
                    "--worker",
                    json.dumps(cfg),
                ],
                check=True,
                stdout=f,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
            )
        print("DONE", cfg["task"], cfg["seed"], cfg.get("name", ""), flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job, plan))
    rows = [json.loads((CACHE / (key(c) + ".json")).read_text()) for c in plan]
    assert len(rows) == len(plan)
    (OUT / "runs.json.gz").write_bytes(
        gzip.compress(
            json.dumps(
                {"schema_version": 1, "runs": rows}, separators=(",", ":")
            ).encode(),
            mtime=0,
        )
    )
    assert load() == rows
    print("Packed", len(rows), "jobs; 40 conditions", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.worker:
        worker(json.loads(a.worker))
    else:
        campaign(a.workers)
