"""One declared adaptive output-rate check, identical recurrent training."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from revision.positive_normalization import install
from revision.reviewer_audit import CACHE, OUT, ROOT, SOURCES, datasets, record, target
from revision.tuning import network, profiles, set_rates

CONFIGS = [
    {
        "task": "ends_ab_readout",
        "seed": s,
        "name": "lower_output",
        "core_rate": 0.003,
        "output_rate": 0.1,
        "epochs": 50,
    }
    for s in range(61001, 61006)
]


def worker(cfg):
    install()
    start = time.time()
    train, test, long = datasets()
    c = network(cfg["seed"], ["a", "b"], ["no", "yes"], profiles()[0])
    set_rates(c, 0.003, 0.1)
    rng = np.random.default_rng(cfg["seed"] + 1000)
    history = {}
    for epoch in range(51):
        if epoch:
            for i in rng.permutation(len(train)):
                seq = train[i]
                c.run(seq, "yes" if target(seq) == 2 else "no", True)
        if epoch in (0, 10, 50):
            digest = c.fingerprint()
            history[str(epoch)] = {
                name: record(c, hs)
                for name, hs in [("train", train), ("unseen", test), ("long", long)]
            }
            assert digest == c.fingerprint()
    sources = dict(SOURCES)
    sources["revision/audit_readout.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return {
        "configuration": cfg,
        "train": train,
        "unseen": test,
        "long": long,
        "history": history,
        "seconds": time.time() - start,
        "source_sha256": sources,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.seed:
        r = worker(next(c for c in CONFIGS if c["seed"] == a.seed))
        (CACHE / f"readout_{a.seed}.json").write_text(
            json.dumps(r, separators=(",", ":"))
        )
    else:
        plan = OUT / "readout_plan.json"
        if plan.exists():
            assert json.loads(plan.read_text()) == CONFIGS
        else:
            plan.write_text(json.dumps(CONFIGS, indent=2) + "\n")

        def job(c):
            if not (CACHE / f"readout_{c['seed']}.json").exists():
                with (ROOT / "output" / f"audit_readout_{c['seed']}.log").open(
                    "w"
                ) as f:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "revision.audit_readout",
                            "--seed",
                            str(c["seed"]),
                        ],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            print("DONE readout", c["seed"], flush=True)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(job, CONFIGS))
        rows = [
            json.loads((CACHE / f"readout_{c['seed']}.json").read_text())
            for c in CONFIGS
        ]
        (OUT / "readout_runs.json.gz").write_bytes(
            gzip.compress(
                json.dumps({"runs": rows}, separators=(",", ":")).encode(), mtime=0
            )
        )
