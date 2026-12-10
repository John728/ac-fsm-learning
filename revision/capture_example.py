"""Actual State/Output memberships for camp-to-campus, with no masked populations."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from revision.core import accuracy, build, overlap

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    start = time.time()
    lex = json.loads((ROOT / "artifacts/lexicon.json").read_text())
    base = {w: tuple(lex["pronunciations"][w]) for w in lex["base_words"]}
    allseq = {w: tuple(s) for w, s in lex["pronunciations"].items()}
    alphabet = sorted({p for s in allseq.values() for p in s})
    c = build(41100, alphabet, list(allseq))
    c.teach(base, 25, 42100)
    seq = allseq["campus"]

    def probe():
        digest = c.fingerprint()
        rows = [c.run(seq[:i]) for i in range(1, len(seq) + 1)]
        assert digest == c.fingerprint()
        return np.array([r["states"][-1] for r in rows]), np.array(
            [r["active"] for r in rows]
        )

    sb, ob = probe()
    oldbefore = accuracy(c, base, list(base))
    c.teach({"campus": seq}, 20, 43100)
    sa, oa = probe()
    oldafter = accuracy(c, base, list(base) + ["campus"])
    matrices = []
    for query, out in [(sb, ob), (sa, oa)]:
        matrix = np.array(
            [[overlap(ref, cap) for cap in query] for ref in sa]
            + [
                [overlap(c.outputs[word], cap) for cap in out]
                for word in ("camp", "campus")
            ]
        )
        matrices.append(matrix)
    np.savez_compressed(
        ROOT / "revision/results/campus_populations.npz",
        state_before=sb,
        state_after=sa,
        output_before=ob,
        output_after=oa,
        before=matrices[0],
        after=matrices[1],
    )
    result = {
        "seed": 41100,
        "base_epochs": 25,
        "campus_presentations": 20,
        "plasticity": "active throughout",
        "replay": False,
        "old_before": oldbefore,
        "old_after": oldafter,
        "campus": accuracy(c, {"campus": seq}, list(base) + ["campus"]),
        "same_prefix_membership": [overlap(sb[i], sa[i]) for i in range(4)],
        "suffix_prepost_membership": [overlap(sb[i], sa[i]) for i in range(4, 6)],
        "reference": "post-acquisition State response to each campus prefix",
        "seconds": time.time() - start,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (ROOT / "revision/results/campus_example.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result, flush=True)
