"""Tables and publication figures from the follow-up's recorded simulations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from datetime import UTC

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from scipy.sparse import csr_matrix

from revision.joint_followup import OUT as DATA
from revision.joint_followup import load
from revision.report import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision/followup_figures"
COLORS = ["#234E70", "#218C82", "#CB7832", "#AF4343", "#777777"]
TASKS = {
    "last_symbol": "Last symbol",
    "parity": "Parity of a",
    "mod3": "Count a modulo 3",
}
MODELS = {
    "original": "Core 0.003",
    "reduced": "Core 0.0001",
    "frozen_random": "Frozen random core",
}


def lexical_metrics(r):
    base, new = r["base_labels"], r["extension_labels"]
    final = r["accuracy_matrix"][-1]
    initially = [w for w in base if r["accuracy_matrix"][0][w]["strict"]]
    return {
        "initial_base": r["base"]["strict"],
        "base_clean": np.mean([final[w]["strict"] for w in base]),
        "new_clean": np.mean([final[w]["strict"] for w in new]),
        "all_clean": np.mean([v["strict"] for v in final.values()]),
        "base_noise": np.mean(
            [r["final_noise"]["per_label"][w]["strict"] for w in base]
        ),
        "new_noise": np.mean([r["final_noise"]["per_label"][w]["strict"] for w in new]),
        "lost_initial": sum(not final[w]["strict"] for w in initially),
        "base_cap_overlap": r["sessions"][-1]["base_cap_overlap"],
    }


def lexical_summary(rows, phase):
    groups = {}
    for r in rows:
        c = r["configuration"]
        if c["task"] == "lexical" and c["phase"] == phase:
            groups.setdefault(c["condition"]["name"], []).append(r)
    return [
        dict(
            name=name,
            condition=rs[0]["configuration"]["condition"],
            **{
                k: stats([lexical_metrics(r)[k] for r in rs])
                for k in lexical_metrics(rs[0])
            },
        )
        for name, rs in sorted(groups.items())
    ]


def select():
    """Only the complete declared discovery block may determine selection."""
    from datetime import datetime

    from revision.joint_followup import additional_discovery, discovery
    from revision.tuning import key

    rows = load()
    planned = {key(c) for c in discovery() + additional_discovery()}
    observed = {
        key(r["configuration"])
        for r in rows
        if r["configuration"].get("phase") == "discovery"
    }
    assert planned == observed, "Discovery is incomplete"
    assert not any(r["configuration"].get("phase") == "confirmation" for r in rows)
    summary = lexical_summary(rows, "discovery")
    eligible = [
        s
        for s in summary
        if s["base_clean"]["mean"] >= 0.95 and s["new_clean"]["mean"] >= 0.95
    ]
    pool = eligible or summary
    ranked = sorted(
        pool,
        key=lambda s: (
            min(s["base_clean"]["mean"], s["new_noise"]["mean"]),
            s["base_clean"]["mean"],
        ),
        reverse=True,
    )
    names = [
        s["name"] for s in ranked if s["name"] not in ("r0.003_e20", "r0.001_e20")
    ][:2]
    selection = {
        "created_utc": datetime.now(UTC).isoformat(),
        "names": names,
        "rule": "Maximize min(base clean, new noisy), require both clean cohorts >=.95 if feasible; exclude two fixed controls",
        "discovery_keys": sorted(planned),
        "eligible_names": [s["name"] for s in eligible],
        "summary": summary,
    }
    p = DATA / "selection.json"
    assert not p.exists(), "Never replace a frozen selection"
    p.write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection, indent=2))


def binary_balanced(task, metric):
    per = metric["per_state"]
    accept = "1" if task == "last_symbol" else "0"
    rejected = [v for q, v in per.items() if q != accept]
    reject_accuracy = sum(v["count"] * v["strict"] for v in rejected) / sum(
        v["count"] for v in rejected
    )
    return 0.5 * per[accept]["strict"] + 0.5 * reject_accuracy


def r31_summary(rows):
    groups = {}
    for r in rows:
        c = r["configuration"]
        if c["task"] != "r31":
            continue
        groups.setdefault((c["automaton"], c["name"]), []).append(r)
    result = []
    for (task, name), rs in sorted(groups.items()):
        for epoch in ("0", "10", "50"):
            for split in ("train", "unseen", "length12", "length20", "length40"):
                values = [r["history"][epoch][split] for r in rs]
                record = {
                    "task": task,
                    "name": name,
                    "epoch": int(epoch),
                    "split": split,
                    "balanced": stats([binary_balanced(task, v) for v in values]),
                }
                for metric in (
                    "strict",
                    "macro_strict",
                    "state_decode",
                    "equivalent",
                    "inequivalent",
                    "exact_equivalent",
                    "exact_inequivalent",
                ):
                    if values[0][metric] is not None:
                        record[metric] = stats([v[metric] for v in values])
                result.append(record)
    return result


def last_symbol_populations(rows):
    """Length-matched control; fixing the final symbol would fix its true state."""
    groups = {}
    for r in rows:
        c = r["configuration"]
        if c["task"] != "r31" or c["automaton"] != "last_symbol":
            continue
        histories = r["unseen"]
        lengths = np.array([len(s) for s in histories])
        q = np.array([s[-1] == "a" for s in histories])
        eligible = np.triu(lengths[:, None] == lengths[None, :], k=1)
        same = q[:, None] == q[None, :]
        for epoch, h in r["history"].items():
            caps = np.asarray(h["unseen_caps"])
            x = csr_matrix(
                (
                    np.ones(caps.size, dtype=np.int32),
                    (np.repeat(np.arange(len(caps)), 30), caps.ravel()),
                ),
                shape=(len(caps), 2000),
            )
            gram = (x @ x.T).toarray() / 30
            metrics = {
                name: float(gram[eligible & mask].mean())
                for name, mask in [("equivalent", same), ("inequivalent", ~same)]
            }
            metrics["exact_equivalent"] = float((gram[eligible & same] == 1).mean())
            groups.setdefault((c["name"], int(epoch)), []).append(metrics)
    return [
        dict(name=name, epoch=epoch, **{k: stats([r[k] for r in rs]) for k in rs[0]})
        for (name, epoch), rs in sorted(groups.items())
    ]


def label_condition(p):
    rate = f"{p['beta']:.4f}".rstrip("0")
    text = (
        f"{rate}/√t; {p['epochs']}×"
        if p["schedule"] == "sqrt"
        else f"{rate}; {p['epochs']}×"
    )
    if p.get("base_epochs", 25) != 25:
        text += f"; base {p['base_epochs']}"
    if p.get("output", 0.4) != 0.4:
        text += f"; O {p['output']}"
    return text


def contrasts(rows):
    groups = {}
    for r in rows:
        c = r["configuration"]
        if c["task"] == "lexical" and c["phase"] == "confirmation":
            groups.setdefault(c["condition"]["name"], {})[c["seed"]] = r
    original = groups["r0.003_e20"]
    out = []
    for name, rs in sorted(groups.items()):
        for metric in ("base_clean", "new_clean", "new_noise", "base_noise"):
            deltas = [
                lexical_metrics(rs[s])[metric] - lexical_metrics(original[s])[metric]
                for s in sorted(rs)
            ]
            out.append(
                {
                    "condition": name,
                    "metric": metric,
                    "paired_difference": stats(deltas),
                }
            )
    return out


def render(rows=None):
    rows = load() if rows is None else rows
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 350,
        }
    )
    summary = {
        "discovery": lexical_summary(rows, "discovery"),
        "confirmation": lexical_summary(rows, "confirmation"),
        "r31": r31_summary(rows),
        "last_symbol_populations": last_symbol_populations(rows),
        "size_discovery": lexical_summary(rows, "size_discovery"),
        "size_confirmation": lexical_summary(rows, "size_confirmation"),
    }
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["confirmation"]:
        (DATA / "contrasts.json").write_text(
            json.dumps(contrasts(rows), indent=2) + "\n"
        )
    figs = []

    def save(fig, name):
        fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
        fig.savefig(
            OUT / f"{name}.pdf",
            bbox_inches="tight",
            metadata={"CreationDate": None, "ModDate": None},
        )
        figs.append((name, fig))

    ds = summary["discovery"]
    if ds:
        ds = sorted(
            ds,
            key=lambda s: (
                s["condition"]["schedule"],
                s["condition"]["epochs"],
                s["condition"]["beta"],
            ),
        )
        fig, axes = plt.subplots(
            1, 3, figsize=(8.6, 6.8), sharey=True, layout="constrained"
        )
        for ax, metric, title in zip(
            axes,
            ["base_clean", "new_clean", "new_noise"],
            [
                "Original words, clean",
                "All eight additions, clean",
                "All eight additions, noisy",
            ],
        ):
            for i, s in enumerate(ds):
                v = s[metric]
                ax.errorbar(
                    100 * v["mean"],
                    i,
                    xerr=100 * v["sd"],
                    fmt="o",
                    color=COLORS[0],
                    ms=4,
                    capsize=2,
                )
            ax.set_title(title)
            ax.set_xlim(-2, 110)
            ax.set_xlabel("Strict recall (%)")
            ax.axvline(
                95 if metric != "new_noise" else 75, color="#999999", lw=0.8, ls="--"
            )
            ax.grid(axis="x", alpha=0.2)
        axes[0].set_yticks(
            range(len(ds)), [label_condition(s["condition"]) for s in ds]
        )
        axes[0].invert_yaxis()
        fig.suptitle(
            "Paired discovery: extension core rate and presentations per word (n = 2)"
        )
        save(fig, "01_joint_discovery")
    cs = summary["confirmation"]
    if cs:
        lookup = {s["name"]: s for s in cs}
        selection = json.loads((DATA / "selection.json").read_text())
        names = list(dict.fromkeys(["r0.003_e20", "r0.001_e20"] + selection["names"]))
        names += [s["name"] for s in cs if s["name"] not in names]
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.8), layout="constrained")
        for j, name in enumerate(names):
            rs = sorted(
                [
                    r
                    for r in rows
                    if r["configuration"].get("phase") == "confirmation"
                    and r["configuration"]["condition"]["name"] == name
                ],
                key=lambda r: r["configuration"]["seed"],
            )
            a = (
                np.array(
                    [
                        [r["base"]["strict"]]
                        + [s["base"]["strict"] for s in r["sessions"]]
                        for r in rs
                    ]
                )
                * 100
            )
            axes[0].plot(
                range(9),
                a.mean(0),
                color=COLORS[j],
                label=label_condition(lookup[name]["condition"]),
            )
            axes[0].fill_between(
                range(9),
                a.mean(0) - a.std(0, ddof=1),
                a.mean(0) + a.std(0, ddof=1),
                color=COLORS[j],
                alpha=0.12,
            )
            for ax, metric in zip(axes[1:], ["new_clean", "new_noise"]):
                vals = np.array([lexical_metrics(r)[metric] for r in rs]) * 100
                ax.bar(j, vals.mean(), color=COLORS[j], alpha=0.8, width=0.65)
                ax.errorbar(
                    j,
                    vals.mean(),
                    yerr=vals.std(ddof=1),
                    color="black",
                    fmt="none",
                    capsize=3,
                    lw=0.8,
                )
                ax.scatter(
                    j + np.linspace(-0.13, 0.13, len(vals)),
                    vals,
                    color="white",
                    edgecolor="black",
                    s=13,
                    zorder=3,
                    lw=0.5,
                )
        for ax, title in zip(
            axes,
            ["Original words, clean", "All additions, clean", "All additions, noisy"],
        ):
            ax.set_title(title)
            ax.set_ylim(0, 106)
            ax.set_ylabel("Strict recall (%)")
            ax.grid(axis="y", alpha=0.2)
        axes[0].set_xticks([0, 2, 4, 6, 8])
        axes[0].set_xlabel("Successive word additions")
        for ax in axes[1:]:
            ax.set_xticks(range(len(names)), [str(i + 1) for i in range(len(names))])
            ax.set_xlabel("Setting (legend order)")
        axes[2].axhline(75, color="#777777", lw=0.8, ls="--")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            [f"{i + 1}. {x}" for i, x in enumerate(labels)],
            loc="outside lower center",
            ncol=2,
            frameon=False,
            fontsize=8,
        )
        fig.suptitle(
            "Fresh confirmation networks and addition orders (n = 5; mean ± SD)"
        )
        save(fig, "02_joint_confirmation")
    rr = summary["r31"]
    for metric, filename, title in [
        ("balanced", "03_r31_behavior", "Terminal classification on unseen histories"),
        (
            "state_decode",
            "04_r31_state_decoding",
            "Hidden-state decoding from training-history State centroids",
        ),
    ]:
        if not rr:
            continue
        fig, axes = plt.subplots(
            1, 3, figsize=(8.8, 3.6), sharey=True, layout="constrained"
        )
        splits = ["train", "unseen", "length12", "length20", "length40"]
        for ax, (task, display) in zip(axes, TASKS.items()):
            for j, (name, model) in enumerate(MODELS.items()):
                group = [
                    next(
                        s
                        for s in rr
                        if s["task"] == task
                        and s["name"] == name
                        and s["epoch"] == 50
                        and s["split"] == sp
                    )
                    for sp in splits
                ]
                m = np.array([s[metric]["mean"] for s in group]) * 100
                sd = np.array([s[metric]["sd"] for s in group]) * 100
                ax.errorbar(
                    range(5),
                    m,
                    yerr=sd,
                    fmt="o-",
                    color=[COLORS[0], COLORS[1], COLORS[4]][j],
                    ms=3,
                    capsize=2,
                    label=model,
                    lw=1,
                )
            chance = 0.5 if metric == "balanced" else 1 / (3 if task == "mod3" else 2)
            ax.axhline(chance * 100, color="#999999", lw=0.8, ls="--")
            ax.set_title(display)
            ax.set_xticks(range(5), ["1-4\ntrain", "5-8\nunseen", "12", "20", "40"])
            ax.set_xlabel("Input length")
            ax.grid(axis="y", alpha=0.2)
            ax.set_ylim(0, 106)
        axes[0].set_ylabel(
            "Binary balanced accuracy (%)"
            if metric == "balanced"
            else "True-state macro accuracy (%)"
        )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=3,
            frameon=False,
            fontsize=8,
        )
        fig.suptitle(title + " (50 epochs; n = 5)")
        save(fig, filename)
    if rr:
        fig, axes = plt.subplots(2, 4, figsize=(8.8, 5.1), layout="constrained")
        for row, task in enumerate(["parity", "mod3"]):
            for col, name in enumerate(MODELS):
                r = next(
                    r
                    for r in rows
                    if r["configuration"]["task"] == "r31"
                    and r["configuration"]["automaton"] == task
                    and r["configuration"]["name"] == name
                    and r["configuration"]["seed"] == 59001
                )
                im = axes[row, col].imshow(
                    r["history"]["50"]["loop_overlap"],
                    vmin=0,
                    vmax=1,
                    cmap="viridis",
                    origin="lower",
                    extent=(0.5, 20.5, 0.5, 20.5),
                    rasterized=True,
                )
                axes[row, col].set_title(MODELS[name], fontsize=9)
            qs = np.arange(1, 21) % (2 if task == "parity" else 3)
            axes[row, 3].imshow(
                qs[:, None] == qs[None, :],
                vmin=0,
                vmax=1,
                cmap="viridis",
                origin="lower",
                extent=(0.5, 20.5, 0.5, 20.5),
                rasterized=True,
            )
            axes[row, 3].set_title("Target-state equivalence", fontsize=9)
            axes[row, 0].set_ylabel(TASKS[task] + "\nNumber of a symbols")
            for ax in axes[row]:
                ax.set_xticks([1, 10, 20])
                ax.set_yticks([1, 10, 20])
                ax.set_xlabel("Number of a symbols")
        fig.colorbar(
            im, ax=axes[:, :3], fraction=0.018, pad=0.015, label="State-cap overlap / k"
        )
        fig.suptitle(
            "Actual population returns along a, aa, …, a²⁰ (declared representative seed 59001)"
        )
        save(fig, "07_r31_cycle_populations")
        fig, axes = plt.subplots(
            1, 3, figsize=(8.8, 3.6), sharey=True, layout="constrained"
        )
        for ax, task in zip(axes, ["last_symbol", "parity", "mod3"]):
            for i, (name, display) in enumerate(MODELS.items()):
                s = (
                    next(
                        s
                        for s in summary["last_symbol_populations"]
                        if s["name"] == name and s["epoch"] == 50
                    )
                    if task == "last_symbol"
                    else next(
                        s
                        for s in rr
                        if s["task"] == task
                        and s["name"] == name
                        and s["epoch"] == 50
                        and s["split"] == "unseen"
                    )
                )
                for offset, metric, color in [
                    (-0.17, "equivalent", COLORS[1]),
                    (0.17, "inequivalent", COLORS[3]),
                ]:
                    v = s[metric]
                    ax.bar(
                        i + offset,
                        v["mean"],
                        width=0.32,
                        color=color,
                        label=(
                            "Equivalent target states"
                            if offset < 0
                            else "Different target states"
                        )
                        if i == 0
                        else None,
                    )
                    ax.errorbar(
                        i + offset,
                        v["mean"],
                        yerr=v["sd"],
                        fmt="none",
                        color="black",
                        lw=0.8,
                        capsize=2,
                    )
            ax.set_title(
                TASKS[task]
                + (
                    "\nLength matched"
                    if task == "last_symbol"
                    else "\nLength + final symbol matched"
                )
            )
            ax.set_xticks(range(3), [".003", ".0001", "Frozen"])
            ax.set_xlabel("Core rate / control")
            ax.set_ylim(0, 1.04)
            ax.grid(axis="y", alpha=0.2)
        axes[0].set_ylabel("Mean State-cap overlap / k")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=2,
            frameon=False,
            fontsize=8,
        )
        fig.suptitle("State populations for different unseen histories (n = 5)")
        save(fig, "06_r31_matched_histories")
    if rr:
        example = next(
            r
            for r in rows
            if r["configuration"]["task"] == "r31"
            and r["configuration"]["automaton"] == "last_symbol"
            and r["configuration"]["name"] == "original"
            and r["configuration"]["seed"] == 59001
        )
        selected = sorted(
            [i for i, s in enumerate(example["unseen"]) if len(s) == 5],
            key=lambda i: (example["unseen"][i][-1], example["unseen"][i]),
        )
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), layout="constrained")
        for ax, epoch, title in zip(
            axes, ["0", "50"], ["Initialization", "After 50 epochs"]
        ):
            caps = np.asarray(example["history"][epoch]["unseen_caps"])[selected]
            x = csr_matrix(
                (
                    np.ones(caps.size, dtype=np.int32),
                    (np.repeat(np.arange(len(caps)), 30), caps.ravel()),
                ),
                shape=(len(caps), 2000),
            )
            im = ax.imshow(
                (x @ x.T).toarray() / 30,
                vmin=0,
                vmax=1,
                cmap="viridis",
                origin="lower",
                rasterized=True,
            )
            ax.set_title(title)
            ax.set_xticks([7.5, 23.5], ["End in a", "End in b"])
            ax.set_yticks([7.5, 23.5], ["End in a", "End in b"])
            ax.axvline(15.5, color="white", lw=0.7)
            ax.axhline(15.5, color="white", lw=0.7)
            ax.set_xlabel("Different held-out histories")
        axes[0].set_ylabel("Different held-out histories")
        fig.colorbar(
            im, ax=axes, fraction=0.025, pad=0.02, label="State-cap overlap / k"
        )
        fig.suptitle("Convergence of all 32 unseen length-5 histories (seed 59001)")
        save(fig, "05_r31_convergence")
    if summary["size_discovery"]:
        confirmed = bool(summary["size_confirmation"])
        large = summary["size_confirmation"] if confirmed else summary["size_discovery"]
        small = summary["confirmation"] if confirmed else summary["discovery"]
        betas = sorted(s["condition"]["beta"] for s in large)
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 3.6), layout="constrained")
        for ax, metric, title in zip(
            axes,
            ["base_clean", "new_clean", "new_noise"],
            ["Original words, clean", "All additions, clean", "All additions, noisy"],
        ):
            for offset, group, color, label in [
                (-0.18, small, COLORS[0], "N=2,000; k=30"),
                (0.18, large, COLORS[1], "N=4,000; k=60"),
            ]:
                selected = [
                    next(
                        s
                        for s in group
                        if s["condition"]["beta"] == b
                        and s["condition"]["epochs"] == 20
                        and s["condition"]["schedule"] == "constant"
                        and s["condition"].get("base_epochs", 25) == 25
                        and s["condition"].get("output", 0.4) == 0.4
                    )
                    for b in betas
                ]
                means = [100 * s[metric]["mean"] for s in selected]
                sd = [100 * s[metric]["sd"] for s in selected]
                ax.bar(
                    np.arange(len(betas)) + offset,
                    means,
                    width=0.34,
                    color=color,
                    label=label,
                    alpha=0.85,
                )
                ax.errorbar(
                    np.arange(len(betas)) + offset,
                    means,
                    yerr=sd,
                    fmt="none",
                    color="black",
                    capsize=3,
                    lw=0.8,
                )
            ax.set_title(title)
            ax.set_xticks(range(len(betas)), [f"{b:g}" for b in betas])
            ax.set_xlabel("Extension core rate")
            ax.set_ylim(0, 110)
            ax.axhline(
                75 if metric == "new_noise" else 95, color="#888888", ls="--", lw=0.8
            )
            ax.grid(axis="y", alpha=0.2)
        axes[0].set_ylabel("Strict recall (%)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=2,
            frameon=False,
            fontsize=8,
        )
        fig.suptitle(
            "Proportional enlargement: "
            + (
                "fresh confirmation (n = 5)"
                if confirmed
                else "exploratory paired screen (n = 2)"
            )
        )
        save(fig, "08_proportional_size")
    with PdfPages(
        OUT / "followup_figures.pdf", metadata={"CreationDate": None, "ModDate": None}
    ) as pdf:
        order = [
            "01_joint_discovery",
            "02_joint_confirmation",
            "03_r31_behavior",
            "04_r31_state_decoding",
            "05_r31_convergence",
            "06_r31_matched_histories",
            "07_r31_cycle_populations",
            "08_proportional_size",
        ]
        for name, fig in sorted(figs, key=lambda item: order.index(item[0])):
            pdf.savefig(fig, bbox_inches="tight")
    for name, fig in figs:
        plt.close(fig)
    return summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--select", action="store_true")
    args = p.parse_args()
    if args.select:
        select()
    else:
        s = render()
        print(
            "Summarized",
            len(s["discovery"]),
            "discovery settings,",
            len(s["confirmation"]),
            "confirmation settings,",
            len(s["r31"]),
            "automaton checkpoint/split groups",
        )
