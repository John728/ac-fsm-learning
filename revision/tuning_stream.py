"""Extend the original synthetic stream's root-branch cadence beyond session ten."""

import numpy as np


def extended_stream(seed, length=6, sessions=20):
    """Match the original first ten sessions, then continue new roots every third."""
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
    metadata = []
    previous = base["b0"]
    for session in range(sessions):
        m = min(4, len(previous) - 1)
        warm = unique(
            0, previous[:m], size=len(previous) if session % 3 else len(previous) + 2
        )
        if session % 3 == 0:
            cold = unique(12 + session // 3)
            kind = "new root branch"
        else:
            anchor = base[f"b{(session + 1) % 8}"]
            cold = unique(0, anchor[:2])
            kind = "new internal branch"
        batches.append({f"n{2 * session}": warm, f"n{2 * session + 1}": cold})
        metadata.append({"session": session + 1, "kinds": ["prefix extension", kind]})
        previous = warm
    return base, batches, metadata
