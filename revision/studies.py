"""Reviewer experiments with fixed AC dynamics, seed lists and budgets."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from revision.core import accuracy, build, geometry, longest, overlap, prefixes

ROOT = Path(__file__).resolve().parents[1]


def tree(q, alphabet, seed):
    rng = np.random.default_rng(seed)
    children = [[] for _ in range(q)]
    parent = [-1]
    for i in range(1, q):
        p = int(rng.choice([j for j in range(i) if len(children[j]) < 2]))
        parent.append(p)
        children[p].append(i)
    rng = np.random.default_rng(seed + 10000)
    edge = {
        i: rng.choice(alphabet, len(c), replace=False) for i, c in enumerate(children)
    }
    paths = [()]
    for i in range(1, q):
        p = parent[i]
        paths.append(paths[p] + (int(edge[p][children[p].index(i)]),))
    return paths, {i: paths[i] for i in range(1, q) if not children[i]}, parent


def capacity(cfg):
    q = cfg["q"]
    a = cfg["alphabet"]
    ns = cfg["ns"]
    seed = cfg["seed"]
    ts = cfg["topology_seed"]
    beta = cfg["beta"]
    paths, seqs, parent = tree(q, a, ts)
    core = build(seed, list(range(a)), list(seqs), ns, beta)

    def probe():
        rows = [core.run(seq) for seq in paths[1:]]
        return np.array([r["states"][-1] for r in rows]), np.array(
            [r["arcs"][-1] for r in rows]
        )

    initial, _initial_a = probe()
    checkpoints = {}
    order = list(seqs)
    rng = np.random.default_rng(seed + 1000)
    for epoch in range(1, 26):
        rng.shuffle(order)
        for lab in order:
            core.run(seqs[lab], lab, True)
        if epoch in (24, 25):
            checkpoints[epoch] = probe()
    before = core.fingerprint()
    post = accuracy(core, seqs)
    assert core.fingerprint() == before
    states = geometry(checkpoints[25][0], checkpoints[24][0], ns)
    arcs = geometry(checkpoints[25][1], checkpoints[24][1], 2000)
    initial_geometry = geometry(initial, initial, ns)
    rng = np.random.default_rng(ts + seed + 80000)
    randomcaps = np.array(
        [np.sort(rng.choice(ns, 30, replace=False)) for _ in paths[1:]]
    )
    random_geometry = geometry(randomcaps, randomcaps, ns)
    visits = {
        str(i): sum(1 for seq in seqs.values() if seq[: len(paths[i])] == paths[i])
        for i in range(1, q)
    }
    return {
        "configuration": cfg,
        "state": states,
        "transition": arcs,
        "initial_state": initial_geometry,
        "random_population_null": random_geometry,
        "terminal": post,
        "initial_to_final": float(
            np.mean([overlap(x, y) for x, y in zip(initial, checkpoints[25][0])])
        ),
        "paths": [list(p) for p in paths],
        "parent": parent,
        "leaf_count": len(seqs),
        "symbol_updates": 25 * sum(map(len, seqs.values())),
        "prefix_visits_per_epoch": visits,
        "weights_unchanged_by_evaluation": True,
    }


def synthetic_stream(seed, length=6, sessions=10):
    rng = np.random.default_rng(seed)
    base = {}
    seen = set()

    def unique(first, prefix=(), size=length):
        for _ in range(10000):
            seq = tuple(prefix) + tuple(
                rng.integers(12, size=size - len(prefix)).tolist()
            )
            if not prefix:
                seq = (first,) + seq[1:]
            if seq not in seen:
                seen.add(seq)
                return seq
        raise RuntimeError("Could not generate unique sequence")

    for i in range(8):
        base[f"b{i}"] = unique(i % 4)
    batches = []
    meta = []
    label = 0
    previous = base["b0"]
    for session in range(sessions):
        m = min(4, len(previous) - 1)
        warm = unique(
            0, previous[:m], size=len(previous) if session % 3 else len(previous) + 2
        )
        if session in (0, 3, 6, 9):
            cold = unique(12 + session // 3)
            kind = "new root branch"
        else:
            anchor = base[f"b{(session + 1) % 8}"]
            cold = unique(0, anchor[:2])
            kind = "new internal branch"
        batch = {f"n{label}": warm, f"n{label + 1}": cold}
        label += 2
        batches.append(batch)
        meta.append({"session": session + 1, "kinds": ["prefix extension", kind]})
        previous = warm
    return base, batches, meta


def serial(core, base, batches, seed, epochs=12, gated=False, consolidated=False):
    all_seen = dict(base)
    core.teach(base, 6, seed + 1000)
    before = accuracy(core, base, list(base), True)
    origin = dict(before["states"])
    previous = dict(origin)
    rows = []
    matrix = [
        {
            lab: int(core.run(seq, candidates=list(base))["prediction"] == lab)
            for lab, seq in base.items()
        }
    ]
    if consolidated:
        core.beta = 0  # Output teaching remains plastic.
    for session, batch in enumerate(batches, 1):
        known = set(prefixes(all_seen))
        gates = {lab: longest(seq, known) if gated else 0 for lab, seq in batch.items()}
        for ep in range(epochs):
            order = list(batch)
            np.random.default_rng(seed + session * 100 + ep).shuffle(order)
            for lab in order:
                if consolidated:
                    core.reset()
                    for token in batch[lab]:
                        core.step(core.symbols[token], False)
                    core.output(lab, True)
                else:
                    core.run(batch[lab], lab, True, gates[lab])
        all_seen.update(batch)
        candidates = list(all_seen)
        digest = core.fingerprint()
        evaluated = accuracy(core, all_seen, candidates, True)
        assert digest == core.fingerprint()
        per = {
            lab: int(core.run(seq, candidates=candidates)["prediction"] == lab)
            for lab, seq in all_seen.items()
        }
        matrix.append(per)
        old = {lab: seq for lab, seq in all_seen.items() if lab not in batch}
        old_metrics = accuracy(core, old, candidates)
        new_metrics = accuracy(core, batch, candidates)
        preservation = [
            overlap(x, y)
            for lab in old
            for x, y in zip(origin[lab], evaluated["states"][lab])
        ]
        step_preservation = [
            overlap(x, y)
            for lab in old
            for x, y in zip(previous[lab], evaluated["states"][lab])
        ]
        reuse = []
        suffix = []
        byword = []
        # Match each new prefix to an actual old trajectory reference.
        old_prefix = {
            tuple(all_seen[lab][: i + 1]): cap
            for lab in old
            for i, cap in enumerate(previous[lab])
        }
        for lab, seq in batch.items():
            m = longest(seq, known)
            path = evaluated["states"][lab]
            for i in range(m):
                reuse.append(overlap(old_prefix[tuple(seq[: i + 1])], path[i]))
            # Novel suffix versus aligned preceding reference of most similar old path.
            anchor = max(old, key=lambda w: longest(seq, set(prefixes({w: old[w]}))))
            for i in range(m, min(len(path), len(previous[anchor]))):
                suffix.append(overlap(previous[anchor][i], path[i]))
            byword.append({"label": lab, "prefix_length": m, "length": len(seq)})
            origin[lab] = path.copy()
        previous = dict(evaluated["states"])
        caps = {
            tuple(seq[: i + 1]): evaluated["states"][lab][i]
            for lab, seq in all_seen.items()
            for i in range(len(seq))
        }
        rows.append(
            {
                "session": session,
                "old": old_metrics,
                "new": new_metrics,
                "all": {
                    k: v for k, v in evaluated.items() if k not in ("states", "arcs")
                },
                "original_preservation": float(np.mean(preservation)),
                "previous_preservation": float(np.mean(step_preservation)),
                "prefix_reuse": float(np.mean(reuse)) if reuse else None,
                "suffix_overlap": float(np.mean(suffix)) if suffix else None,
                "prefix_count": len(caps),
                "distinct_states": len({tuple(v) for v in caps.values()}),
                "new_words": byword,
            }
        )
    return {
        "base": {k: v for k, v in before.items() if k not in ("states", "arcs")},
        "sessions": rows,
        "accuracy_matrix": matrix,
        "sequences": {lab: list(seq) for lab, seq in all_seen.items()},
    }


def continual(cfg):
    base, batches, meta = synthetic_stream(cfg["stream_seed"], cfg["length"])
    labels = list(base) + [lab for b in batches for lab in b]
    control = cfg["control"]
    core = build(
        cfg["seed"], list(range(16)), labels, beta=0 if control == "random" else 0.003
    )
    return {
        "configuration": cfg,
        "schedule": meta,
        **serial(
            core, base, batches, cfg["seed"], 12, False, control == "consolidated"
        ),
    }


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            new[j] = min(new[j - 1] + 1, row[j] + 1, row[j - 1] + (x != y))
        row = new
    return row[-1]


def edit_cases(sequences, alphabet):
    allcases = []
    for lab, seq in sequences.items():
        for kind in ("deletion", "substitution", "insertion"):
            cases = []
            if kind == "deletion":
                cases = [seq[:i] + seq[i + 1 :] for i in range(len(seq))]
            elif kind == "substitution":
                cases = [
                    seq[:i] + (x,) + seq[i + 1 :]
                    for i in range(len(seq))
                    for x in alphabet
                    if x != seq[i]
                ]
            else:
                cases = [
                    seq[:i] + (x,) + seq[i:]
                    for i in range(len(seq) + 1)
                    for x in alphabet
                ]
            for changed in cases:
                allcases.append((kind, lab, changed, 1 / len(sequences) / len(cases)))
    return allcases


def lexical(cfg):
    lex = json.loads((ROOT / "artifacts/lexicon.json").read_text())
    base = {w: tuple(lex["pronunciations"][w]) for w in lex["base_words"]}
    ext = {w: tuple(lex["pronunciations"][w]) for w in lex["extension_words"]}
    allseq = base | ext
    alphabet = sorted({x for seq in allseq.values() for x in seq})
    core = build(cfg["seed"], alphabet, list(allseq), beta=cfg["beta"])
    seed = cfg["seed"]
    core.teach(base, 25, seed + 1000)
    pre = accuracy(core, base, list(base), True)
    checkpoint = core.checkpoint()

    def popmap(metrics, sequences):
        return {
            tuple(seq[: i + 1]): metrics["states"][lab][i]
            for lab, seq in sequences.items()
            for i in range(len(seq))
        }

    canonical = popmap(pre, base)
    results = {
        "configuration": cfg,
        "base": {k: v for k, v in pre.items() if k not in ("states", "arcs")},
        "noise": [],
        "edits": {},
        "extensions": {},
    }
    digest = core.fingerprint()
    # Paired lost intended neurons, replacement streams and competitors across all networks/controls.
    for rho in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        measurements = {m: [] for m in ("erasure", "random", "mixture")}
        for trial in range(10):
            for wi, (lab, seq) in enumerate(base.items()):
                rng = np.random.default_rng(
                    900000 + round(rho * 100) * 10000 + trial * 100 + wi
                )
                clamps = {m: [] for m in measurements}
                for token in seq:
                    original = core.symbols[token]
                    n = round(rho * 30)
                    perm = rng.permutation(original)
                    keep = perm[n:]
                    outside = np.setdiff1d(
                        np.arange(2000), original, assume_unique=True
                    )
                    competitors = [x for x in alphabet if x != token]
                    comp = competitors[int(rng.integers(len(competitors)))]
                    random = rng.choice(outside, n, replace=False)
                    mixture = rng.choice(core.symbols[comp], n, replace=False)
                    clamps["erasure"].append(np.sort(keep))
                    clamps["random"].append(np.sort(np.r_[keep, random]))
                    clamps["mixture"].append(np.sort(np.r_[keep, mixture]))
                for mode, samples in measurements.items():
                    r = core.run(seq, clamps=clamps[mode], candidates=list(base))
                    own = [
                        overlap(cap, canonical[seq[: i + 1]])
                        for i, cap in enumerate(r["states"])
                    ]
                    samples.append(
                        {
                            "correct": float(r["prediction"] == lab),
                            "strict": float(r["prediction"] == lab and r["ties"] == 1),
                            "fractional": float((lab in r["best"]) / r["ties"]),
                            "tie": float(r["ties"] > 1),
                            "overlap": float(np.mean(own)),
                        }
                    )
        for mode, rows in measurements.items():
            results["noise"].append(
                {
                    "rho": rho,
                    "mode": mode,
                    **{key: float(np.mean([r[key] for r in rows])) for key in rows[0]},
                }
            )
    # Enumerate all possible single edits; macro-average words, uniformly weighted edit operations within word.
    edit_rows = {
        kind: {
            "neural": 0.0,
            "trie": 0.0,
            "neural_strict": 0.0,
            "trie_strict": 0.0,
            "ties_neural": 0.0,
            "ties_trie": 0.0,
            "cases": 0,
        }
        for kind in ("deletion", "substitution", "insertion")
    }
    cache = {}
    ambiguity = {kind: {} for kind in edit_rows}
    for kind, lab, changed, weight in edit_cases(base, alphabet):
        if changed not in cache:
            r = core.run(changed, candidates=list(base))
            dist = {w: edit_distance(changed, s) for w, s in base.items()}
            v = min(dist.values())
            best = [w for w, d in dist.items() if d == v]
            cache[changed] = (r["best"], best)
        neural, trie = cache[changed]
        row = edit_rows[kind]
        row["neural"] += weight * (lab in neural) / len(neural)
        row["trie"] += weight * (lab in trie) / len(trie)
        row["neural_strict"] += weight * (len(neural) == 1 and lab in neural)
        row["trie_strict"] += weight * (len(trie) == 1 and lab in trie)
        row["ties_neural"] += weight * (len(neural) > 1)
        row["ties_trie"] += weight * (len(trie) > 1)
        row["cases"] += 1
        mass = ambiguity[kind].setdefault(changed, {})
        mass[lab] = mass.get(lab, 0) + weight
    for kind, row in edit_rows.items():
        row["channel_ceiling"] = sum(max(x.values()) for x in ambiguity[kind].values())
    results["edits"] = edit_rows
    assert digest == core.fingerprint()
    results["frozen_evaluation_verified"] = True
    for protocol in ("successive_unfrozen", "successive_gated", "batch_unfrozen"):
        core.restore(checkpoint)
        known = set(prefixes(base))
        seen = dict(base)
        origin = dict(pre["states"])
        rows = []
        # Order rotates deterministically across the five prespecified seeds.
        order = list(ext)
        np.random.default_rng(seed + 2000).shuffle(order)
        batches = (
            [{w: ext[w]} for w in order] if protocol.startswith("successive") else [ext]
        )
        for session, batch in enumerate(batches, 1):
            beforepaths = {w: core.run(seq)["states"] for w, seq in batch.items()}
            gates = {
                w: longest(seq, known) if protocol.endswith("gated") else 0
                for w, seq in batch.items()
            }
            core.teach(batch, 20, seed + 2000 + session, gates)
            oldseq = dict(seen)
            seen.update(batch)
            post = accuracy(core, seen, list(seen), True)
            old = accuracy(core, oldseq, list(seen))
            new = accuracy(core, batch, list(seen))
            oldpop = {
                tuple(seq[: i + 1]): origin[w][i]
                for w, seq in oldseq.items()
                for i in range(len(seq))
            }
            perword = []
            for w, seq in batch.items():
                m = longest(seq, known)
                trajectory = post["states"][w]
                perword.append(
                    {
                        "word": w,
                        "prefix_length": m,
                        "suffix_length": len(seq) - m,
                        "prefix_reuse": float(
                            np.mean(
                                [
                                    overlap(trajectory[i], oldpop[seq[: i + 1]])
                                    for i in range(m)
                                ]
                            )
                        )
                        if m
                        else None,
                        "suffix_prepost": float(
                            np.mean(
                                [
                                    overlap(trajectory[i], beforepaths[w][i])
                                    for i in range(m, len(seq))
                                ]
                            )
                        )
                        if m < len(seq)
                        else None,
                    }
                )
            preservation = float(
                np.mean(
                    [
                        overlap(cap, post["states"][w][i])
                        for w, seq in oldseq.items()
                        for i, cap in enumerate(origin[w])
                    ]
                )
            )
            rows.append(
                {
                    "session": session,
                    "old": old,
                    "new": new,
                    "base_retention": accuracy(core, base, list(seen)),
                    "preservation": preservation,
                    "words": perword,
                    "candidate_count": len(seen),
                }
            )
            for w in batch:
                origin[w] = post["states"][w].copy()
            known = set(prefixes(seen))
        results["extensions"][protocol] = {"sessions": rows, "order": order}
    return results


def reuse(cfg):
    seed = cfg["seed"]
    rng = np.random.default_rng(seed + 3000)
    base = {f"b{i}": tuple(rng.integers(12, size=20).tolist()) for i in range(8)}
    core = build(seed, list(range(12)), list(base) + ["new"])
    core.teach(base, 6, seed + 1000)
    checkpoint = core.checkpoint()
    rows = []
    suffix = tuple(rng.integers(12, size=10).tolist())
    warm = base["b0"][:10]
    cold = tuple(rng.integers(12, size=10).tolist())
    while any(tuple(s[:10]) == cold for s in base.values()):
        cold = tuple(rng.integers(12, size=10).tolist())
    for name, prefix in [("established", warm), ("unfamiliar", cold)]:
        core.restore(checkpoint)
        seq = prefix + suffix
        curve = []
        for epoch in range(1, 17):
            core.run(seq, "new", True)
            pred = core.run(seq)["prediction"]
            hits = []
            for trial in range(10):
                gen = np.random.default_rng(seed + 80000 + trial)
                clamps = []
                for x in seq:
                    cap = core.symbols[x]
                    keep = gen.choice(cap, 24, replace=False)
                    outside = np.setdiff1d(np.arange(2000), cap)
                    clamps.append(np.r_[keep, gen.choice(outside, 6, replace=False)])
                hits.append(core.run(seq, clamps=clamps)["prediction"] == "new")
            curve.append(
                {
                    "epoch": epoch,
                    "clean": float(pred == "new"),
                    "noisy": float(np.mean(hits)),
                }
            )
        rows.append(
            {
                "condition": name,
                "curve": curve,
                "retention": accuracy(core, base),
                "sequence": list(seq),
            }
        )
    return {"configuration": cfg, "conditions": rows}


def dispatch(cfg):
    start = time.time()
    r = globals()[cfg["study"]](cfg)
    r["seconds"] = time.time() - start
    r["code_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), Path(__file__).with_name("core.py")]
    }
    return r
