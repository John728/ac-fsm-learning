"""Four-area model reconstructed from the retained notebooks and methods.

The original scripts/ directory was ignored and is absent from Git. This module
is an explicit reconstruction, not the recovered submission implementation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from pyac import Area, Assembly, Connection, Hebbian, Homeostasis, Network, NetworkSpec


@dataclass(frozen=True)
class Parameters:
    n: int = 2000
    k: int = 30
    p: float = 0.2
    p_out: float = 0.4
    beta: float = 0.003
    beta_out: float = 0.4


DEFAULT_PARAMETERS = Parameters()


def disjoint_caps(area, labels, n, k, seed):
    if len(labels) * k > n:
        raise ValueError(
            f"{area}: {len(labels)} disjoint populations do not fit in {n} neurons"
        )
    order = np.random.default_rng(seed).permutation(n)
    return {
        label: Assembly(area, order[i * k : (i + 1) * k])
        for i, label in enumerate(labels)
    }


def build_network(seed, symbols, labels, parameters=DEFAULT_PARAMETERS):
    p = parameters
    spec = NetworkSpec(
        areas=(
            Area("symbol", p.n, p.k, kind="input"),
            Area("transition", p.n, p.k),
            Area("state", p.n, p.k),
            Area("word", p.n, p.k),
        ),
        connections=(
            Connection("symbol", "transition", p=p.p),
            Connection("state", "transition", p=p.p),
            Connection("transition", "state", p=p.p),
            Connection("state", "state", p=p.p),
            Connection("state", "word", p=p.p_out, plasticity=Hebbian(p.beta_out)),
            Connection("transition", "word", p=p.p_out, plasticity=Hebbian(p.beta_out)),
        ),
        plasticity=Hebbian(p.beta),
        homeostasis=Homeostasis(mode="incoming_l1", on_init=True, interval=1),
    )
    return (
        Network(spec, seed=seed),
        disjoint_caps("symbol", symbols, p.n, p.k, seed + 1),
        disjoint_caps("word", labels, p.n, p.k, seed + 2),
    )


def corrupt(active, rho, rng, n, competitor=None):
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    k = len(active.indices)
    count = round(rho * k)
    if not count:
        return active
    pool = (
        np.setdiff1d(np.arange(n), active.indices)
        if competitor is None
        else competitor.indices
    )
    replacement = rng.choice(pool, count, replace=False)
    keep = rng.choice(active.indices, k - count, replace=False)
    return Assembly(active.area, np.concatenate((keep, replacement)))


def present(
    net,
    symbols,
    outputs,
    sequence,
    label=None,
    train=False,
    prefix_gate=0,
    rho=0.0,
    rng=None,
    mixture=False,
):
    """Reset, update A then S per symbol, then teach/read O once.

    Evaluation always disables normalization as well as plasticity. prefix_gate
    is an externally supplied length; zero means plasticity on the entire path.
    Output ties choose the first label in the supplied ordered mapping.
    """
    if train and rho:
        raise ValueError("This protocol trains only on clean inputs")
    net.clear_activity()
    states = []
    for t, token in enumerate(sequence):
        active = symbols[token]
        if rho:
            if rng is None:
                raise ValueError("Corruption requires an explicit random generator")
            competitor = None
            if mixture:
                alternatives = [key for key in symbols if key != token]
                competitor = symbols[alternatives[int(rng.integers(len(alternatives)))]]
            active = corrupt(active, rho, rng, net.areas["symbol"].n, competitor)
        learn = train and t >= prefix_gate
        net.step(
            clamps={"symbol": active},
            targets=("transition",),
            plasticity=learn,
            normalize=learn,
        )
        net.clear_activity("symbol")
        net.step(targets=("state",), plasticity=learn, normalize=learn)
        states.append(net.assembly("state").indices.copy())
    forced = {"word": outputs[label]} if train else None
    net.step(
        targets=("word",), forced_activations=forced, plasticity=train, normalize=train
    )
    active = net.assembly("word").indices
    scores = [len(np.intersect1d(active, a.indices)) for a in outputs.values()]
    prediction = list(outputs)[int(np.argmax(scores))]
    ties = np.count_nonzero(np.asarray(scores) == max(scores)) > 1
    return prediction, np.asarray(states), bool(ties)


def train_epochs(net, symbols, outputs, sequences, epochs, seed, gates=None):
    rng = np.random.default_rng(seed)
    order = list(sequences)
    for _ in range(epochs):
        rng.shuffle(order)
        for label in order:
            present(
                net,
                symbols,
                outputs,
                sequences[label],
                label,
                train=True,
                prefix_gate=0 if gates is None else gates[label],
            )


def evaluate(net, symbols, outputs, sequences, **options):
    rows = [
        present(net, symbols, outputs, sequence, **options)
        for sequence in sequences.values()
    ]
    return {
        "accuracy": float(
            np.mean([row[0] == label for row, label in zip(rows, sequences)])
        ),
        "ties": sum(row[2] for row in rows),
        "trajectories": {label: row[1] for row, label in zip(rows, sequences)},
    }


def weight_hash(net):
    digest = hashlib.sha256()
    for key, matrix in net.weights.items():
        digest.update(repr(key).encode())
        for array in (matrix.indptr, matrix.indices, matrix.data):
            digest.update(array.tobytes())
    return digest.hexdigest()


def prefixes(sequences):
    return list(
        dict.fromkeys(
            tuple(s[:i]) for s in sequences.values() for i in range(1, len(s) + 1)
        )
    )


def shared_prefix_length(sequence, known):
    return max(
        (i for i in range(1, len(sequence) + 1) if tuple(sequence[:i]) in known),
        default=0,
    )


def state_readability(queries, references, n, k):
    """Consecutive-epoch population decoding; lower reference index wins ties."""

    def binary(caps):
        result = np.zeros((len(caps), n), dtype=np.float64)
        result[np.arange(len(caps))[:, None], caps] = 1
        return result

    overlaps = binary(queries) @ binary(references).T / k
    own = np.diag(overlaps).copy()
    pred = overlaps.argmax(axis=1)
    ties = (overlaps == overlaps.max(axis=1, keepdims=True)).sum(axis=1) > 1
    np.fill_diagonal(overlaps, -1)
    nearest = overlaps.max(axis=1)
    return {
        "state_accuracy": float(np.mean(pred == np.arange(len(queries)))),
        "same": float(own.mean()),
        "nearest": float(nearest.mean()),
        "margin": float((own - nearest).mean()),
        "ties": int(ties.sum()),
        "unique": len(np.unique(np.sort(queries, axis=1), axis=0)) / len(queries),
    }
