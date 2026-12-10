"""Rate, schedule and size interventions using the unchanged paper equations."""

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
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyac import Area, Connection, Hebbian, Homeostasis, Network, NetworkSpec

from revision.core import KEYS, Core, accuracy, geometry, overlap
from revision.positive_normalization import install
from revision.studies import synthetic_stream

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision/tuning_results"
CACHE = OUT / "checkpoints"
SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def profiles():
    def p(
        name,
        base=0.003,
        core=None,
        output=0.4,
        schedule="constant",
        na=2000,
        ns=2000,
        no=2000,
    ):
        return {
            "name": name,
            "base_core": base,
            "core": base if core is None else core,
            "output": output,
            "schedule": schedule,
            "na": na,
            "ns": ns,
            "no": no,
        }

    return [
        p("baseline"),
        p("frozen_random", base=0),
        p("core_1e-3", base=0.001),
        p("core_3e-4", base=0.0003),
        p("core_1e-4", base=0.0001),
        p("extension_core_3e-4", core=0.0003),
        p("readout_0.1", output=0.1),
        p("readout_0.03", output=0.03),
        p("joint_3e-4_0.1", base=0.0003, output=0.1),
        p("joint_3e-4_0.03", base=0.0003, output=0.03),
        p("core_inverse", core=0.001, schedule="inverse_core"),
        p("joint_inverse", core=0.001, output=0.1, schedule="inverse"),
        p("joint_geometric", core=0.001, output=0.1, schedule="geometric"),
        p("recurrent_4000", na=4000, ns=4000),
        p("output_4000", no=4000),
        p("dynamic_4000", na=4000, ns=4000, no=4000),
        p("recurrent_4000_joint", base=0.0003, output=0.1, na=4000, ns=4000),
    ]


def network(seed, symbols, labels, profile, n=2000, k=30):
    sizes = {
        "symbol": n,
        "transition": profile["na"],
        "state": profile["ns"],
        "word": profile["no"],
    }
    spec = NetworkSpec(
        areas=tuple(
            Area(a, size, k, kind="input" if a == "symbol" else "dynamic")
            for a, size in sizes.items()
        ),
        connections=tuple(
            Connection(
                a,
                b,
                p=0.4 if b == "word" else 0.2,
                plasticity=Hebbian(0.4) if b == "word" else None,
            )
            for a, b in KEYS
        ),
        plasticity=Hebbian(profile["base_core"]),
        homeostasis=Homeostasis(mode="incoming_l1", on_init=True, interval=1),
    )
    net = Network(spec, seed=seed)

    def caps(items, offset, size):
        if len(items) * k > size:
            raise ValueError("Disjoint encoder exceeds area size")
        order = np.random.default_rng(seed + offset).permutation(size)
        return {x: np.sort(order[i * k : (i + 1) * k]) for i, x in enumerate(items)}

    return Core(
        net, caps(symbols, 1, n), caps(labels, 2, sizes["word"]), profile["base_core"]
    )


def set_rates(core, beta, output):
    """Replace immutable parameter records; leave weights/activity untouched."""
    connections = tuple(
        replace(c, plasticity=Hebbian(output)) if c.target == "word" else c
        for c in core.net.spec.connections
    )
    core.net.spec = replace(
        core.net.spec, plasticity=Hebbian(beta), connections=connections
    )
    core.net.connections = {c.key: c for c in connections}
    core.beta = beta


def rates(profile, session):
    beta = profile["core"]
    output = profile["output"]
    schedule = profile["schedule"]
    if schedule in ("inverse", "inverse_core"):
        beta /= session
    if schedule == "inverse":
        output /= np.sqrt(session)
    if schedule == "geometric":
        beta *= 0.8 ** (session - 1)
        output *= 0.9 ** (session - 1)
    return float(beta), float(output)


def evaluate(core, sequences, candidates):
    rows = {}
    states = {}
    arcs = {}
    for label, sequence in sequences.items():
        r = core.run(sequence, candidates=candidates)
        scores = r["scores"]
        index = candidates.index(label)
        rows[label] = {
            "accuracy": float(r["prediction"] == label),
            "strict": float(r["prediction"] == label and r["ties"] == 1),
            "fractional": float((label in r["best"]) / r["ties"]),
            "ties": int(r["ties"]),
            "prediction": r["prediction"],
            "output_margin": int(scores[index] - np.max(np.delete(scores, index))),
        }
        states[label] = r["states"]
        arcs[label] = r["arcs"]
    return rows, states, arcs


def mean_scores(rows, labels):
    return {
        key: float(np.mean([rows[w][key] for w in labels]))
        for key in ("accuracy", "strict", "fractional", "output_margin")
    }


def noisy(core, sequences, candidates, trials):
    per = {}
    for wi, (label, seq) in enumerate(sequences.items()):
        strict = []
        fractional = []
        for trial in range(trials):
            rng = np.random.default_rng(883100 + wi * 100 + trial)
            clamps = []
            for token in seq:
                cap = core.symbols[token]
                count = round(0.2 * core.k)
                keep = rng.permutation(cap)[count:]
                outside = np.setdiff1d(
                    np.arange(core.sizes["symbol"]), cap, assume_unique=True
                )
                clamps.append(
                    np.sort(np.r_[keep, rng.choice(outside, count, replace=False)])
                )
            r = core.run(seq, clamps=clamps, candidates=candidates)
            strict.append(r["prediction"] == label and r["ties"] == 1)
            fractional.append((label in r["best"]) / r["ties"])
        per[label] = {
            "strict": float(np.mean(strict)),
            "fractional": float(np.mean(fractional)),
        }
    return {
        "strict": float(np.mean([v["strict"] for v in per.values()])),
        "fractional": float(np.mean([v["fractional"] for v in per.values()])),
        "per_label": per,
        "trials": trials,
    }


def run(cfg):
    start = time.time()
    install()
    profile = cfg["profile"]
    seed = cfg["seed"]
    length = cfg["length"]
    sessions = cfg.get("sessions", 10)
    if cfg.get("extended_roots", False):
        from revision.tuning_stream import extended_stream

        base, batches, meta = extended_stream(cfg["stream_seed"], length, sessions)
    else:
        base, batches, meta = synthetic_stream(cfg["stream_seed"], length, sessions)
    allseq = base.copy()
    for batch in batches:
        allseq.update(batch)
    symbols = list(range(max(16, max(x for s in allseq.values() for x in s) + 1)))
    c = network(
        seed,
        symbols,
        list(allseq),
        profile,
        n=profile.get("ni", 2000),
        k=profile.get("k", 30),
    )
    c.teach(base, 6, seed + 1000)
    seen = base.copy()
    labels = list(seen)
    before, initial, _ = evaluate(c, seen, labels)
    origin = {w: v.copy() for w, v in initial.items()}
    refs = {w: v[-1].copy() for w, v in initial.items()}
    initial_noise = noisy(c, seen, labels, cfg.get("noise_trials", 3))
    matrix = [before]
    rows = []
    mode = cfg.get("exposure", "fixed")
    maximum = cfg.get("maximum_epochs", 12)
    for session, batch in enumerate(batches, 1):
        beta, out = rates(profile, session)
        set_rates(c, beta, out)
        old = list(seen)
        labels = old + list(batch)
        first = None
        core_epochs = 0
        trace = []
        for epoch in range(1, maximum + 1):
            if c.beta != 0:
                core_epochs += 1
            order = list(batch)
            np.random.default_rng(seed + session * 100 + epoch - 1).shuffle(order)
            for w in order:
                c.run(batch[w], w, True)
            acquisition = accuracy(c, batch, labels)
            if acquisition["strict"] == 1 and first is None:
                first = epoch
                if mode == "core_stopped":
                    set_rates(c, 0, out)
            trace.append({"epoch": epoch, **acquisition})
            if mode == "stopped" and acquisition["strict"] == 1:
                break
        seen.update(batch)
        digest = c.fingerprint()
        measured, states, _ = evaluate(c, seen, labels)
        assert c.fingerprint() == digest
        matrix.append(measured)
        preservation = float(
            np.mean(
                [
                    overlap(cap, states[w][i], c.k)
                    for w in old
                    for i, cap in enumerate(origin[w])
                ]
            )
        )
        base_pres = float(
            np.mean(
                [
                    overlap(cap, states[w][i], c.k)
                    for w in base
                    for i, cap in enumerate(initial[w])
                ]
            )
        )
        for w in batch:
            origin[w] = states[w].copy()
            refs[w] = states[w][-1].copy()
        rows.append(
            {
                "session": session,
                "epochs": epoch,
                "core_epochs": core_epochs,
                "first_strict_acquisition": first,
                "core_rate": beta,
                "output_rate": out,
                "old": mean_scores(measured, old),
                "base": mean_scores(measured, list(base)),
                "new": mean_scores(measured, list(batch)),
                "all": mean_scores(measured, labels),
                "original_preservation": preservation,
                "base_preservation": base_pres,
                "acquisition_curve": trace,
            }
        )
        print(
            f"{profile['name']} L={length} {session}/{sessions}: all={rows[-1]['all']['strict']:.3f} new={rows[-1]['new']['strict']:.3f}",
            flush=True,
        )
    digest = c.fingerprint()
    final_noise = noisy(c, seen, labels, cfg.get("noise_trials", 3))
    assert digest == c.fingerprint()
    terminal = geometry(
        np.array([states[w][-1] for w in seen]),
        np.array([refs[w] for w in seen]),
        c.sizes["state"],
        c.k,
    )
    return {
        "configuration": cfg,
        "base": mean_scores(before, list(base)),
        "initial_noise": initial_noise,
        "sessions": rows,
        "accuracy_matrix": matrix,
        "final_noise": final_noise,
        "terminal_geometry": terminal,
        "sequences": {w: list(s) for w, s in seen.items()},
        "schedule": meta,
        "seconds": time.time() - start,
        "source_sha256": SOURCE_SHA256,
    }


def key(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def archived():
    path = OUT / "runs.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt") as f:
        rows = json.load(f)["runs"]
    return {key(r["configuration"]): r for r in rows}


def load():
    records = archived()
    for path in CACHE.glob("*.json"):
        r = json.loads(path.read_text())
        records[key(r["configuration"])] = r
    return list(records.values())


def discovery_configs():
    return [
        {
            "stage": "screen",
            "profile": p,
            "seed": s,
            "stream_seed": t,
            "length": 6,
            "exposure": "fixed",
            "maximum_epochs": 12,
            "noise_trials": 3,
        }
        for p in profiles()
        for s, t in ((51001, 61001), (51002, 61002))
    ]


def campaign(configurations, workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "output/tuning_logs"
    logs.mkdir(parents=True, exist_ok=True)

    def job(cfg):
        name = key(cfg)
        path = CACHE / (name + ".json")
        if path.exists():
            return
        if name in archived():
            return
        with open(logs / (name + ".log"), "w") as f:
            subprocess.run(
                [sys.executable, "-m", "revision.tuning", "--worker", json.dumps(cfg)],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
                env=os.environ.copy(),
            )
        print(
            "DONE",
            cfg["stage"],
            cfg["profile"]["name"],
            cfg["seed"],
            cfg["length"],
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job, configurations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--configs")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.worker:
        configuration = json.loads(args.worker)
        path = CACHE / (key(configuration) + ".json")
        if not path.exists():
            result = run(configuration)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2) + "\n")
            temp.replace(path)
    else:
        configurations = (
            json.loads(Path(args.configs).read_text())
            if args.configs
            else discovery_configs()
        )
        (OUT / "screen_plan.json").write_text(
            json.dumps(configurations, indent=2) + "\n"
        ) if not args.configs else None
        campaign(configurations, args.workers)
