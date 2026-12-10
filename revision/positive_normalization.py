"""Bit-identical L1 normalization without copying positive sparse matrices.

For this paper all synapses are positive and all updates are multiplicative
Hebbian. abs(W) equals W exactly. Calling sparse.sum on W instead of abs(W)
avoids a graph-sized allocation while preserving the order and all arithmetic.
Unknown/signed/plasticity variants fall back to the original pyac method.
"""

from collections.abc import Iterable

import numpy as np
from pyac import Hebbian, Network

from revision.normalization_divide import column_sum, divide

ORIGINAL = Network.normalize


def normalize(self, targets: Iterable[str] | None = None):
    eligible = self.spec.homeostasis.mode == "incoming_l1" and all(
        c.inhibitory_fraction == 0
        and isinstance(c.plasticity or self.spec.plasticity, Hebbian)
        for c in self.connections.values()
    )
    if not eligible:
        return ORIGINAL(self, targets)
    if isinstance(targets, str):
        raise TypeError("targets must be an iterable of area names, not a string")
    names = tuple(targets) if targets is not None else tuple(self.areas)
    for target in names:
        area = self._require_area(target)
        keys = self.incoming[target]
        if not keys:
            continue
        denominator = np.zeros(area.n, dtype=np.float64)
        for key in keys:
            denominator += column_sum(self.weights[key])
        safe = np.where(denominator > 0.0, denominator, 1.0)
        for key in keys:
            matrix = self.weights[key]
            divide(matrix, safe)


def install():
    Network.normalize = normalize
