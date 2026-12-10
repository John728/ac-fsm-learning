import json
import time
from pathlib import Path

import numpy as np
from pyac import Assembly

from revision.core import Core, native


def validate(n, ns, k, steps):
    ref, s, o = native(91, list(range(5)), list(range(4)), ns, n=n, k=k)
    independent, s2, o2 = native(91, list(range(5)), list(range(4)), ns, n=n, k=k)
    fast = Core(independent, s2, o2)
    rng = np.random.default_rng(71)
    matches = 0
    start = time.time()
    for j in range(steps):
        seq = rng.integers(5, size=4).tolist()
        label = j % 4
        learn = j % 3 != 0
        ref.clear_activity()
        tr = []
        ar = []
        for token in seq:
            ref.step(
                clamps={"symbol": Assembly("symbol", s[token])},
                targets=("transition",),
                plasticity=learn,
                normalize=learn,
            )
            ref.clear_activity("symbol")
            ref.step(targets=("state",), plasticity=learn, normalize=learn)
            tr.append(ref.assembly("state").indices)
            ar.append(ref.assembly("transition").indices)
        ref.step(
            targets=("word",),
            forced_activations={"word": Assembly("word", o[label])} if learn else None,
            plasticity=learn,
            normalize=learn,
        )
        actual = fast.run(seq, label, learn)
        np.testing.assert_array_equal(actual["states"], tr)
        np.testing.assert_array_equal(actual["arcs"], ar)
        output = actual["active"]
        np.testing.assert_array_equal(output, ref.assembly("word").indices)
        for key in ref.weights:
            np.testing.assert_array_equal(fast.w[key].data, ref.weights[key].data)
        matches += 1
    error = max(
        float(np.max(np.abs(fast.w[key].data - ref.weights[key].data)))
        for key in fast.w
    )
    assert error < 2e-13, error
    before = fast.fingerprint()
    fast.run([0, 1, 2, 3])
    assert before == fast.fingerprint()
    return {
        "n": n,
        "ns": ns,
        "k": k,
        "sequences": matches,
        "max_weight_error": error,
        "seconds": time.time() - start,
    }


if __name__ == "__main__":
    r = [validate(120, 240, 6, 60), validate(2000, 2000, 30, 12)]
    print(json.dumps(r, indent=2))
    Path("revision/results/engine_validation.json").write_text(
        json.dumps(r, indent=2) + "\n"
    )
