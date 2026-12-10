"""Bounded local process runner; each result is atomic and configuration checked."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "revision/results"


def name(c):
    return (
        c["study"]
        + "_"
        + hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
    )


def configs():
    out = []
    conditions = (
        [(q, 8, 2000) for q in (8, 16, 32, 48, 64)]
        + [(32, a, 2000) for a in (2, 4, 16)]
        + [(q, 8, n) for n in (4000, 8000) for q in (32, 64)]
    )
    for q, a, ns in conditions:
        for ts, seed in zip((11, 22, 33, 44, 55), (41101, 41202, 41303, 41404, 41505)):
            for beta in (0.003, 0.0):
                out.append(
                    {
                        "study": "capacity",
                        "q": q,
                        "alphabet": a,
                        "ns": ns,
                        "topology_seed": ts,
                        "seed": seed,
                        "beta": beta,
                    }
                )
    for i, seed in enumerate((41100, 41200, 41300, 41400, 41500)):
        for length in (6, 20):
            for control in ("learned", "random", "consolidated"):
                out.append(
                    {
                        "study": "continual",
                        "seed": seed,
                        "stream_seed": (101, 202, 303, 404, 505)[i],
                        "length": length,
                        "control": control,
                    }
                )
        for beta in (0.003, 0.0):
            out.append({"study": "lexical", "seed": seed, "beta": beta})
        out.append({"study": "reuse", "seed": seed})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--study")
    p.add_argument("--ns", type=int)
    a = p.parse_args()
    RESULTS.mkdir(exist_ok=True, parents=True)
    if a.worker:
        from revision.positive_normalization import install
        from revision.studies import dispatch

        install()
        cfg = json.loads(a.worker)
        path = RESULTS / (name(cfg) + ".json")
        from revision.storage import get

        if get(cfg) is not None:
            print("Archived", name(cfg), flush=True)
            raise SystemExit(0)
        if path.exists():
            assert json.loads(path.read_text())["configuration"] == cfg
            print("Cached", name(cfg), flush=True)
            raise SystemExit(0)
        lock = path.with_suffix(".lock")
        while True:
            if path.exists():
                assert json.loads(path.read_text())["configuration"] == cfg
                print("Cached", name(cfg), flush=True)
                raise SystemExit(0)
            try:
                with open(lock, "x") as claim:
                    claim.write(str(os.getpid()))
                break
            except FileExistsError:
                time.sleep(1)
        try:
            result = dispatch(cfg)
            result["normalization_execution"] = {
                "method": "positive-sparse-sum identity",
                "max_validated_weight_error": 0.0,
                "source_sha256": hashlib.sha256(
                    (ROOT / "revision/positive_normalization.py").read_bytes()
                ).hexdigest(),
            }
            import uuid

            tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(path)
            print(name(cfg), round(result["seconds"], 1), flush=True)
        finally:
            lock.unlink(missing_ok=True)
    else:
        cs = configs()
        (RESULTS / "campaign.json").write_text(
            json.dumps(
                {
                    "protocol": "fixed AC, five paired graph/network instances; no hyperparameter search",
                    "configurations": cs,
                },
                indent=2,
            )
            + "\n"
        )
        cs = [
            c
            for c in cs
            if (not a.study or c["study"] == a.study)
            and (not a.ns or c.get("ns") == a.ns)
        ]
        # Interleave studies so useful results arrive throughout the campaign.
        buckets = {k: [] for k in ("capacity", "continual", "lexical", "reuse")}
        for c in cs:
            buckets[c["study"]].append(c)
        buckets["capacity"].sort(
            key=lambda c: (c["ns"], c["q"], c["alphabet"], c["seed"], c["beta"])
        )
        cs = []
        while any(buckets.values()):
            for values in buckets.values():
                if values:
                    cs.append(values.pop(0))
        pending = []
        from revision.storage import get

        for cfg in cs:
            if get(cfg) is not None:
                continue
            path = RESULTS / (name(cfg) + ".json")
            if path.exists():
                old = json.loads(path.read_text())
                assert old["configuration"] == cfg
            else:
                pending.append(cfg)
        logs = ROOT / "output/revision_logs"
        logs.mkdir(parents=True, exist_ok=True)
        active = []
        done = len(cs) - len(pending)
        failed = []
        print("Jobs", len(cs), "cached", done, "pending", len(pending), flush=True)
        while pending or active:
            while pending and len(active) < a.workers:
                cfg = pending.pop(0)
                with open(logs / (name(cfg) + ".log"), "w") as log:
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "revision.run",
                            "--worker",
                            json.dumps(cfg),
                        ],
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=os.environ.copy(),
                    )
                active.append((proc, cfg, log))
            for proc, cfg, log in active[:]:
                code = proc.poll()
                if code is not None:
                    log.close()
                    active.remove((proc, cfg, log))
                    if code:
                        failed.append(cfg)
                        print(
                            "FAILED",
                            name(cfg),
                            "log",
                            str(logs / (name(cfg) + ".log")),
                            flush=True,
                        )
                    else:
                        done += 1
                        print("DONE", done, "/", len(cs), name(cfg), flush=True)
            time.sleep(1)
        if failed:
            raise SystemExit(f"{len(failed)} jobs failed")
