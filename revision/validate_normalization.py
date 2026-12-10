import json
import time
import types
from pathlib import Path

import numpy as np
from pyac import Assembly, Network

from revision import normalization_divide
from revision.core import native
from revision.positive_normalization import ORIGINAL, normalize


def check(n, ns, k, steps):
    ref, s, o = native(54, list(range(5)), list(range(4)), ns, n=n, k=k)
    Network.normalize = normalize
    try:
        opt, _s2, _o2 = native(54, list(range(5)), list(range(4)), ns, n=n, k=k)
    finally:
        Network.normalize = ORIGINAL
    opt.normalize = types.MethodType(normalize, opt)
    for key in ref.weights:
        np.testing.assert_array_equal(ref.weights[key].data, opt.weights[key].data)
    rng = np.random.default_rng(61)
    count = 0
    start = time.time()
    for j in range(steps):
        seq = rng.integers(5, size=3).tolist()
        lab = j % 4
        learn = j % 3 != 0
        for net in (ref, opt):
            net.clear_activity()
            for x in seq:
                net.step(
                    clamps={"symbol": Assembly("symbol", s[x])},
                    targets=("transition",),
                    plasticity=learn,
                    normalize=learn,
                )
                net.clear_activity("symbol")
                net.step(targets=("state",), plasticity=learn, normalize=learn)
            net.step(
                targets=("word",),
                forced_activations={"word": Assembly("word", o[lab])}
                if learn
                else None,
                plasticity=learn,
                normalize=learn,
            )
        for a in ref.areas:
            np.testing.assert_array_equal(
                ref.assembly(a).indices, opt.assembly(a).indices
            )
        for key in ref.weights:
            np.testing.assert_array_equal(ref.weights[key].data, opt.weights[key].data)
        count += 1
    return {
        "n": n,
        "state_neurons": ns,
        "k": k,
        "identical_sequences": count,
        "max_weight_error": 0.0,
        "compiled_loop_used": bool(normalization_divide.LIBRARY),
        "seconds": time.time() - start,
    }


if __name__ == "__main__":
    rows = [
        check(120, 240, 6, 60),
        check(2000, 2000, 30, 12),
        check(2000, 4000, 30, 3),
        check(2000, 8000, 30, 3),
    ]
    print(json.dumps(rows, indent=2), flush=True)
    Path("revision/results/normalization_validation.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )
