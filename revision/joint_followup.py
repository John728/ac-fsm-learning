"""Within-model lexical tuning and terminal-supervised finite-automaton probes."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    import fcntl
except ImportError:  # Single-dispatcher campaigns also work on Windows.
    fcntl = None

from revision.core import overlap
from revision.positive_normalization import install
from revision.tuning import (
    ROOT,
    evaluate,
    key,
    mean_scores,
    network,
    noisy,
    profiles,
    set_rates,
)

OUT = ROOT / "revision/followup_results"
CACHE = OUT / "checkpoints"
SOURCES = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [
        Path(__file__),
        ROOT / "revision/core.py",
        ROOT / "revision/tuning.py",
        ROOT / "revision/positive_normalization.py",
        ROOT / "revision/normalization_divide.py",
        ROOT / "revision/normalize_positive.c",
    ]
}


def lexical_choices():
    choices = [
        {"name": f"r{b:g}_e{e}", "beta": b, "epochs": e, "schedule": "constant"}
        for e in (10, 20)
        for b in (0.001, 0.0015, 0.002, 0.0025, 0.003)
    ]
    choices += [
        {"name": f"r{b:g}_e{e}", "beta": b, "epochs": e, "schedule": "constant"}
        for e, bs in [(30, (0.0015, 0.002, 0.003)), (40, (0.001, 0.0015))]
        for b in bs
    ]
    choices += [
        {"name": f"sqrt{b:g}_e20", "beta": b, "epochs": 20, "schedule": "sqrt"}
        for b in (0.003, 0.006)
    ]
    return choices


def discovery():
    return [
        {
            "task": "lexical",
            "phase": "discovery",
            "seed": s,
            "order_seed": s + 10000,
            "condition": p,
            "noise_trials": 3,
        }
        for s in range(57001, 57003)
        for p in lexical_choices()
    ]


def additional_choices():
    return [
        {
            "name": f"base50_r{b:g}_e20",
            "beta": b,
            "epochs": 20,
            "schedule": "constant",
            "base_epochs": 50,
        }
        for b in (0.001, 0.002, 0.003)
    ] + [
        {
            "name": "r0.001_e40_out0.2",
            "beta": 0.001,
            "epochs": 40,
            "schedule": "constant",
            "output": 0.2,
        }
    ]


def additional_discovery():
    return [
        {
            "task": "lexical",
            "phase": "discovery",
            "seed": s,
            "order_seed": s + 10000,
            "condition": p,
            "noise_trials": 3,
        }
        for s in range(57001, 57003)
        for p in additional_choices()
    ]


def size_choices():
    return [
        {
            "name": f"n4000k60_r{b:g}_e20",
            "beta": b,
            "epochs": 20,
            "schedule": "constant",
            "n": 4000,
            "k": 60,
        }
        for b in (0.001, 0.003)
    ]


def size_discovery():
    return [
        {
            "task": "lexical",
            "phase": "size_discovery",
            "seed": s,
            "order_seed": s + 10000,
            "condition": p,
            "noise_trials": 3,
        }
        for s in range(57001, 57003)
        for p in size_choices()
    ]


def confirmation():
    selection = json.loads((OUT / "selection.json").read_text())
    choices = {p["name"]: p for p in lexical_choices() + additional_choices()}
    names = list(dict.fromkeys(["r0.003_e20", "r0.001_e20"] + selection["names"]))
    if any(choices[name].get("base_epochs", 25) == 50 for name in names):
        names = list(dict.fromkeys(names + ["base50_r0.003_e20"]))
    return [
        {
            "task": "lexical",
            "phase": "confirmation",
            "seed": s,
            "order_seed": s + 10000,
            "condition": choices[name],
            "noise_trials": 10,
        }
        for s in range(58001, 58006)
        for name in names
    ]


def lexical(cfg):
    start = time.time()
    install()
    lex = json.loads((ROOT / "artifacts/lexicon.json").read_text())
    base = {w: tuple(lex["pronunciations"][w]) for w in lex["base_words"]}
    additions = {w: tuple(lex["pronunciations"][w]) for w in lex["extension_words"]}
    allseq = base | additions
    size = cfg["condition"].get("n", 2000)
    active = cfg["condition"].get("k", 30)
    profile = dict(profiles()[0], na=size, ns=size, no=size)
    c = network(
        cfg["seed"],
        sorted({x for s in allseq.values() for x in s}),
        list(allseq),
        profile,
        n=size,
        k=active,
    )
    c.teach(base, cfg["condition"].get("base_epochs", 25), cfg["seed"] + 1000)
    before, origin, _ = evaluate(c, base, list(base))
    base_digest = c.fingerprint()
    seen = base.copy()
    order = list(additions)
    np.random.default_rng(cfg["order_seed"]).shuffle(order)
    rows, matrix = [], [before]
    p = cfg["condition"]
    for session, word in enumerate(order, 1):
        beta = p["beta"] / (np.sqrt(session) if p["schedule"] == "sqrt" else 1)
        set_rates(c, float(beta), p.get("output", 0.4))
        c.teach({word: additions[word]}, p["epochs"], cfg["seed"] + 2000 + session)
        old = list(seen)
        seen[word] = additions[word]
        digest = c.fingerprint()
        measured, states, _ = evaluate(c, seen, list(seen))
        assert c.fingerprint() == digest
        rows.append(
            {
                "session": session,
                "word": word,
                "core_rate": float(beta),
                "epochs": p["epochs"],
                "output_rate": p.get("output", 0.4),
                "base": mean_scores(measured, list(base)),
                "old": mean_scores(measured, old),
                "new": mean_scores(measured, [word]),
                "all": mean_scores(measured, list(seen)),
                "base_cap_overlap": float(
                    np.mean(
                        [
                            overlap(cap, states[w][i], k=c.k)
                            for w in base
                            for i, cap in enumerate(origin[w])
                        ]
                    )
                ),
            }
        )
        matrix.append(measured)
    digest = c.fingerprint()
    final_noise = noisy(c, seen, list(seen), cfg["noise_trials"])
    assert c.fingerprint() == digest
    return {
        "configuration": cfg,
        "base": mean_scores(before, list(base)),
        "base_fingerprint": base_digest,
        "sessions": rows,
        "accuracy_matrix": matrix,
        "final_noise": final_noise,
        "base_labels": list(base),
        "extension_labels": list(additions),
        "sequences": {w: list(s) for w, s in seen.items()},
        "order": order,
        "source_sha256": SOURCES,
        "seconds": time.time() - start,
    }


def state(task, seq):
    if task == "last_symbol":
        return int(seq[-1] == "a")
    if task == "parity":
        return seq.count("a") % 2
    if task == "mod3":
        return seq.count("a") % 3
    raise ValueError(task)


def label(task, seq):
    q = state(task, seq)
    return "yes" if (q == 1 if task == "last_symbol" else q == 0) else "no"


def strings(lo, hi):
    return [
        tuple(s) for n in range(lo, hi + 1) for s in itertools.product("ab", repeat=n)
    ]


def automaton_sets(task):
    train, test = strings(1, 4), strings(5, 8)
    states = 3 if task == "mod3" else 2
    rng = np.random.default_rng(77000)
    long = []
    for length in (12, 20, 40):
        for q in range(states):
            chosen = set()
            while len(chosen) < 24:
                seq = tuple(rng.choice(["a", "b"], size=length))
                if state(task, seq) == q:
                    chosen.add(seq)
            long += sorted(chosen)
    assert not (set(train) & set(test)) and not (set(train) & set(long))
    return train, test, long


def population_summary(task, histories, caps):
    # Match pair length and last symbol; exclude identical histories.
    same, different = [], []
    for i, a in enumerate(histories):
        for j in range(i):
            b = histories[j]
            if len(a) == len(b) and a[-1] == b[-1]:
                v = overlap(caps[i], caps[j])
                (same if state(task, a) == state(task, b) else different).append(v)

    def avg(x):
        return float(np.mean(x)) if x else None

    return {
        "equivalent": avg(same),
        "inequivalent": avg(different),
        "equivalent_pairs": len(same),
        "inequivalent_pairs": len(different),
        "exact_equivalent": avg([v == 1 for v in same]),
        "exact_inequivalent": avg([v == 1 for v in different]),
    }


def probe_automaton(c, task, train, test, long):
    digest = c.fingerprint()
    n = c.sizes["state"]
    nq = 3 if task == "mod3" else 2

    def record(histories):
        caps, hits, qs = [], [], []
        for seq in histories:
            r = c.run(seq, candidates=["no", "yes"])
            caps.append(r["states"][-1].tolist())
            hits.append(bool(r["prediction"] == label(task, seq) and r["ties"] == 1))
            qs.append(state(task, seq))
        return np.array(caps), np.array(hits), np.array(qs)

    train_caps, train_hits, train_q = record(train)
    centroid = np.zeros((nq, n))
    for q in range(nq):
        for cap in train_caps[train_q == q]:
            centroid[q, cap] += 1
        centroid[q] /= np.sum(train_q == q)

    def metrics(histories, records):
        caps, hits, qs = records
        score = centroid[:, caps].sum(axis=2).T
        correct = (score.argmax(axis=1) == qs) & (
            (score == score.max(axis=1, keepdims=True)).sum(axis=1) == 1
        )
        return dict(
            strict=float(hits.mean()),
            macro_strict=float(np.mean([hits[qs == q].mean() for q in range(nq)])),
            state_decode=float(np.mean([correct[qs == q].mean() for q in range(nq)])),
            per_state={
                str(q): {
                    "count": int(np.sum(qs == q)),
                    "strict": float(hits[qs == q].mean()),
                    "decode": float(correct[qs == q].mean()),
                }
                for q in range(nq)
            },
            **population_summary(task, histories, caps),
        )

    test_records, long_records = record(test), record(long)
    groups = {
        "train": metrics(train, (train_caps, train_hits, train_q)),
        "unseen": metrics(test, test_records),
    }
    for length in (12, 20, 40):
        ix = np.array([len(s) == length for s in long])
        groups[f"length{length}"] = metrics(
            [s for s in long if len(s) == length], tuple(x[ix] for x in long_records)
        )
    loop = record([tuple("a" * i) for i in range(1, 21)])[0]
    groups["loop_caps"] = loop.tolist()
    groups["loop_overlap"] = [[overlap(a, b) for b in loop] for a in loop]
    # Retain actual caps for re-analysis rather than only a preselected metric.
    groups["train_caps"] = train_caps.tolist()
    groups["unseen_caps"] = test_records[0].tolist()
    groups["long_caps"] = long_records[0].tolist()
    groups["centroids"] = centroid.tolist()
    assert digest == c.fingerprint(), "Probe changed weights"
    return groups


def r31_configs():
    return [
        {
            "task": "r31",
            "automaton": t,
            "seed": s,
            "core_rate": b,
            "name": name,
            "epochs": 50,
        }
        for t in ("last_symbol", "parity", "mod3")
        for name, b in [("original", 0.003), ("reduced", 0.0001), ("frozen_random", 0)]
        for s in range(59001, 59006)
    ]


def r31(cfg):
    start = time.time()
    install()
    task = cfg["automaton"]
    train, test, long = automaton_sets(task)
    p = dict(profiles()[0], base_core=cfg["core_rate"])
    c = network(cfg["seed"], ["a", "b"], ["no", "yes"], p)
    rng = np.random.default_rng(cfg["seed"] + 1000)
    history = {"0": probe_automaton(c, task, train, test, long)}
    # Repeated output classes: Core.teach's unique-label dictionary is unsuitable.
    for epoch in range(1, cfg["epochs"] + 1):
        for i in rng.permutation(len(train)):
            seq = train[i]
            c.run(seq, label(task, seq), True)
        if epoch in (10, cfg["epochs"]):
            history[str(epoch)] = probe_automaton(c, task, train, test, long)
    return {
        "configuration": cfg,
        "train": [list(s) for s in train],
        "unseen": [list(s) for s in test],
        "long": [list(s) for s in long],
        "history": history,
        "source_sha256": SOURCES,
        "seconds": time.time() - start,
    }


def load():
    rows = {}
    if (OUT / "runs.json.gz").exists():
        with gzip.open(OUT / "runs.json.gz", "rt") as f:
            saved = json.load(f)["runs"]
        for r in saved:
            rows[key(r["configuration"])] = r
    for p in CACHE.glob("*.json"):
        r = json.loads(p.read_text())
        rows[key(r["configuration"])] = r
    return list(rows.values())


def campaign(configs, workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "output/followup_logs"
    logs.mkdir(parents=True, exist_ok=True)
    done = {key(r["configuration"]) for r in load()}

    def job(cfg):
        k = key(cfg)
        if k in done:
            return
        with (logs / f"{k}.log").open("w") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "revision.joint_followup",
                    "--worker",
                    json.dumps(cfg),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
                check=True,
            )
        print(
            "DONE",
            cfg["task"],
            cfg.get("automaton", cfg.get("condition", {}).get("name")),
            cfg["seed"],
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job, configs))


def pack():
    rows = sorted(load(), key=lambda r: key(r["configuration"]))
    payload = json.dumps(
        {"schema_version": 1, "runs": rows}, separators=(",", ":")
    ).encode()
    (OUT / "runs.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    with gzip.open(OUT / "runs.json.gz", "rt") as f:
        assert json.load(f)["runs"] == rows
    print("Packed", len(rows), "runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument(
        "--phase",
        choices=["discovery", "additional_discovery", "confirmation", "r31"],
        default="discovery",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.worker:
        cfg = json.loads(args.worker)
        CACHE.mkdir(parents=True, exist_ok=True)
        p = CACHE / f"{key(cfg)}.json"
        # Independent dispatchers may help with a long campaign. Only one worker
        # executes a given configuration; a second waits and reads its cache.
        with p.with_suffix(".lock").open("w") as lock:
            if fcntl is not None:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if not p.exists():
                result = lexical(cfg) if cfg["task"] == "lexical" else r31(cfg)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(result) + "\n")
                tmp.replace(p)
    elif args.pack:
        pack()
    else:
        configs = {
            "discovery": discovery,
            "additional_discovery": additional_discovery,
            "confirmation": confirmation,
            "r31": r31_configs,
        }[args.phase]()
        p = OUT / f"{args.phase}_plan.json"
        if p.exists():
            assert json.loads(p.read_text()) == configs
        else:
            p.write_text(json.dumps(configs, indent=2) + "\n")
        campaign(configs, args.workers)
