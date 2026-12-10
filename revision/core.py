"""Paper-specific measurements using the unchanged pyac simulator."""

from __future__ import annotations

import hashlib

import numpy as np
from pyac import Area, Assembly, Connection, Hebbian, Homeostasis, Network, NetworkSpec

KEYS = (
    ("symbol", "transition"),
    ("state", "transition"),
    ("transition", "state"),
    ("state", "state"),
    ("state", "word"),
    ("transition", "word"),
)


def native(seed, symbols, labels, ns=2000, beta=0.003, n=2000, k=30):
    sizes = {"symbol": n, "transition": n, "state": ns, "word": n}
    spec = NetworkSpec(
        areas=tuple(
            Area(a, sizes[a], k, kind="input" if a == "symbol" else "dynamic")
            for a in sizes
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
        plasticity=Hebbian(beta),
        homeostasis=Homeostasis(mode="incoming_l1", on_init=True, interval=1),
    )
    net = Network(spec, seed=seed)

    def caps(items, offset):
        if len(items) * k > n:
            raise ValueError("Disjoint external codes exceed area size")
        order = np.random.default_rng(seed + offset).permutation(n)
        return {x: np.sort(order[i * k : (i + 1) * k]) for i, x in enumerate(items)}

    return net, caps(symbols, 1), caps(labels, 2)


class Core:
    """Direct pyac execution; no alternative numerical backend."""

    def __init__(self, net, symbols, outputs, beta=0.003):
        self.net = net
        self.w = net.weights
        self.sizes = {a: v.n for a, v in net.areas.items()}
        self.k = net.areas["state"].k
        self.symbols = symbols
        self.outputs = outputs
        self.beta = beta
        self.membership = np.zeros((len(outputs), self.sizes["word"]), dtype=bool)
        for i, v in enumerate(outputs.values()):
            self.membership[i, v] = True
        self.labels = list(outputs)
        self.reset()

    def reset(self):
        self.net.clear_activity()
        self.s = np.empty(0, dtype=np.int64)
        self.a = np.empty(0, dtype=np.int64)

    def step(self, inp, learn=False):
        learn = bool(learn and self.beta != 0)
        self.net.step(
            clamps={"symbol": Assembly("symbol", inp)},
            targets=("transition",),
            plasticity=learn,
            normalize=learn,
        )
        self.net.clear_activity("symbol")
        self.net.step(targets=("state",), plasticity=learn, normalize=learn)
        self.a = self.net.assembly("transition").indices
        self.s = self.net.assembly("state").indices

    def output(self, label=None, learn=False, candidates=None):
        r = self.net.step(
            targets=("word",),
            forced_activations={"word": Assembly("word", self.outputs[label])}
            if learn
            else None,
            plasticity=learn,
            normalize=learn,
        )
        active = r.assemblies["word"].indices
        drive = r.inputs["word"]
        scores = self.membership[:, active].sum(axis=1)
        ix = (
            np.arange(len(self.labels))
            if candidates is None
            else np.array([self.labels.index(v) for v in candidates])
        )
        scores = scores[ix]
        best = np.flatnonzero(scores == scores.max())
        pred = self.labels[ix[best[0]]]
        return {
            "prediction": pred,
            "ties": len(best),
            "best": [self.labels[ix[j]] for j in best],
            "scores": scores,
            "drive": drive,
            "active": active,
        }

    def run(self, seq, label=None, learn=False, gate=0, clamps=None, candidates=None):
        self.reset()
        states = []
        arcs = []
        for t, x in enumerate(seq):
            inp = self.symbols[x] if clamps is None else clamps[t]
            self.step(inp, learn and t >= gate)
            states.append(self.s.copy())
            arcs.append(self.a.copy())
        out = self.output(label, learn, candidates)
        out["states"] = np.array(states)
        out["arcs"] = np.array(arcs)
        return out

    def teach(self, sequences, epochs, seed, gates=None):
        rng = np.random.default_rng(seed)
        order = list(sequences)
        for _ in range(epochs):
            rng.shuffle(order)
            for lab in order:
                self.run(sequences[lab], lab, True, 0 if gates is None else gates[lab])

    def checkpoint(self):
        return self.net.snapshot()

    def restore(self, checkpoint):
        self.net.restore(checkpoint)
        self.w = self.net.weights
        self.reset()

    def fingerprint(self):
        h = hashlib.sha256()
        for key in KEYS:
            for a in (self.w[key].data, self.w[key].indices, self.w[key].indptr):
                h.update(a.tobytes())
        return h.hexdigest()


def build(seed, symbols, labels, ns=2000, beta=0.003, n=2000, k=30):
    net, s, o = native(seed, symbols, labels, ns, beta, n, k)
    return Core(net, s, o, beta)


def accuracy(core, sequences, candidates=None, trajectories=False):
    hits = []
    strict = []
    fractional = []
    ties = []
    states = {}
    arcs = {}
    for lab, seq in sequences.items():
        r = core.run(seq, candidates=candidates)
        hits.append(r["prediction"] == lab)
        strict.append(r["prediction"] == lab and r["ties"] == 1)
        fractional.append((lab in r["best"]) / r["ties"])
        ties.append(r["ties"] > 1)
        if trajectories:
            states[lab] = r["states"]
            arcs[lab] = r["arcs"]
    result = {
        "accuracy": float(np.mean(hits)),
        "strict": float(np.mean(strict)),
        "fractional": float(np.mean(fractional)),
        "tie_rate": float(np.mean(ties)),
    }
    if trajectories:
        result.update(states=states, arcs=arcs)
    return result


def overlap(a, b, k=30):
    return len(np.intersect1d(a, b, assume_unique=True)) / k


def prefixes(seqs):
    return list(
        dict.fromkeys(tuple(s[:i]) for s in seqs.values() for i in range(1, len(s) + 1))
    )


def longest(seq, known):
    return max(
        (i for i in range(1, len(seq) + 1) if tuple(seq[:i]) in known), default=0
    )


def geometry(query, reference, n, k=30):
    q = np.zeros((len(query), n))
    r = np.zeros((len(reference), n))
    q[np.arange(len(query))[:, None], query] = 1
    r[np.arange(len(reference))[:, None], reference] = 1
    gram = q @ r.T / k
    own = np.diag(gram).copy()
    best = gram == gram.max(axis=1, keepdims=True)
    correct = best[np.arange(len(query)), np.arange(len(query))]
    ties = best.sum(axis=1)
    top = gram.argmax(axis=1) == np.arange(len(query))
    np.fill_diagonal(gram, -1)
    near = gram.max(axis=1)
    counts = q.sum(axis=0)
    used = counts[counts > 0] / counts.sum()
    return {
        "accuracy": float(top.mean()),
        "strict": float(np.mean(correct & (ties == 1))),
        "fractional": float(np.mean(correct / ties)),
        "tie_rate": float(np.mean(ties > 1)),
        "same": float(own.mean()),
        "nearest": float(near.mean()),
        "margin": float((own - near).mean()),
        "unique": len(np.unique(query, axis=0)) / len(query),
        "effective_neurons": float(np.exp(-np.sum(used * np.log(used)))),
        "per_state_same": own.tolist(),
        "per_state_nearest": near.tolist(),
    }
