"""Summarise the paired phoneme audit from stored neuron indices, without pyac."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision/results/campus_audit"
SEEDS = range(41100, 41600, 100)
MODES = ("before", "single", "readout", "batch", "gated")


def common(a, b):
    """Broadcast over probes, counting intersection on final (neuron) axis."""
    return (a[..., :, None] == b[..., None, :]).any(-1).sum(-1)


def report(seed):
    path = ROOT / "artifacts/populations"
    meta = json.loads((path / f"manifest_{seed}.json").read_text())
    idx = [
        meta["prefixes"].index(["K", "AE", "M", "P", "AH", "S"][:i])
        for i in range(1, 7)
    ]
    with np.load(path / f"populations_{seed}.npz") as archive:
        initial, old, extended = [
            archive[key + "_clean"][idx] for key in ("untrained", "base", "extended")
        ]
    rows = {
        "archive_initial_to_base": common(initial, old).tolist(),
        "archive_base_to_extended": common(old, extended).tolist(),
    }
    with np.load(OUT / f"{seed}.npz") as data:
        base = data["before_state"]
        rows["base_matches_archive"] = bool(np.array_equal(old, base))
        rows["gated_matches_archive"] = bool(
            np.array_equal(extended, data["gated_state"])
        )
        for mode in MODES:
            s = data[mode + "_state"]
            out = data[mode + "_output"]
            targets = data[mode + "_targets"]
            same = common(base, s)
            # Each output target is fixed, including before the new label was taught.
            scores = common(targets[:, None, :], out[None, :, :])
            noisy = data[mode + "_noisy_states"]
            nearest = {
                key: common(s[4:, None, :], data[mode + "_" + key]).max(-1).tolist()
                for key in ("old", "alt", "context")
            }
            rows[mode] = {
                "state": same.tolist(),
                "transition": common(
                    data["before_transition"], data[mode + "_transition"]
                ).tolist(),
                "target": scores.tolist(),
                "max_shared": nearest,
                "fixed_path_mass_ratio": (
                    data[mode + "_input_mass"] / data["before_input_mass"]
                ).tolist(),
                "noisy_match": common(noisy, s[-2:]).mean(0).tolist(),
                "noisy_campus": float(data[mode + "_noisy_correct"].mean()),
            }
    return rows


def figure_data():
    """Compare each history to that network's final references, then average."""
    panels = {"before": [], "after": []}
    for seed in SEEDS:
        with np.load(OUT / f"{seed}.npz") as data:
            refs = data["gated_state"]
            targets = data["before_targets"]
            for key, stage in (("before", "before"), ("after", "gated")):
                states = common(refs[:, None, :], data[stage + "_state"][None, :, :])
                outputs = common(
                    targets[:, None, :], data[stage + "_output"][None, :, :]
                )
                panels[key].append(np.vstack((states, outputs)) / refs.shape[1])
    return {key: np.mean(values, axis=0) for key, values in panels.items()}


if __name__ == "__main__":
    summary = {seed: report(seed) for seed in SEEDS}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for mode in MODES:
        rows = [r[mode] for r in summary.values()]
        print(mode)
        for key in (
            "state",
            "transition",
            "target",
            "fixed_path_mass_ratio",
            "noisy_match",
            "noisy_campus",
        ):
            print(key, np.round(np.mean([r[key] for r in rows], axis=0), 4))
        print(
            "max intersections",
            {
                k: np.max([r["max_shared"][k] for r in rows], axis=0).tolist()
                for k in ("old", "alt", "context")
            },
        )
