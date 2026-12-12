"""Reanalyse saved audit measurements and render publication figures."""

from __future__ import annotations

import gzip
import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from revision.report import stats
from revision.reviewer_audit import OUT, ROOT, load, target

FIG = ROOT / "revision/audit_figures"
NAMES = {
    "original": "Original core .003",
    "reduced": "Reduced core",
    "freeze_learned": "Freeze trained core",
    "lower_output": "Output .1",
    "frozen_random": "Frozen random core",
}
COLORS = ["#234E70", "#218C82", "#CB7832", "#777777"]


def read(path):
    return json.load(gzip.open(path, "rt"))["runs"]


def lexical_metrics(r):
    base, new = r["base_labels"], r["extension_labels"]
    matrix = r["accuracy_matrix"]
    final = matrix[-1]
    noise = r["final_noise"]["per_label"]
    out = {}
    for group, labels in [("base", base), ("new", new)]:
        out[group + "_clean"] = float(np.mean([final[w]["strict"] for w in labels]))
        out[group + "_noise"] = float(np.mean([noise[w]["strict"] for w in labels]))
    out["initial_base"] = float(np.mean([matrix[0][w]["strict"] for w in base]))
    return out


def lexical_summary(rows):
    groups = {}
    for r in rows:
        for c in r["conditions"]:
            groups.setdefault(c["name"], []).append(c)
    return {
        name: {
            k: stats([lexical_metrics(r)[k] for r in rs])
            for k in lexical_metrics(rs[0])
        }
        for name, rs in groups.items()
    }


def balanced(hits, accept):
    hits = np.asarray(hits, dtype=float)
    accept = np.asarray(accept, dtype=bool)
    assert accept.any() and (~accept).any()
    return float((hits[accept].mean() + hits[~accept].mean()) / 2)


def dfa_metrics(run, epoch, split, length=None):
    histories = run[split]
    records = run["history"][str(epoch)][split]
    if length is not None:
        ix = [i for i, s in enumerate(histories) if len(s) == length]
        histories = [histories[i] for i in ix]
        records = [records[i] for i in ix]
    train = run["history"][str(epoch)]["train"]
    tq = np.array([target(tuple(s)) for s in run["train"]])
    centroids = np.zeros((3, 2000))
    for q in range(3):
        for r in [r for i, r in enumerate(train) if tq[i] == q]:
            centroids[q, r["state"]] += 1
        centroids[q] /= (tq == q).sum()
    caps = np.array([r["state"] for r in records])
    qs = np.array([target(tuple(s)) for s in histories])
    score = centroids[:, caps].sum(axis=2).T
    decoded = (score.argmax(axis=1) == qs) & (
        (score == score.max(axis=1, keepdims=True)).sum(axis=1) == 1
    )
    hits = [
        r["prediction"] == ("yes" if q == 2 else "no") and r["ties"] == 1
        for r, q in zip(records, qs)
    ]
    last = [(s[-1] == "b") == (q == 2) for s, q in zip(histories, qs)]
    from scipy.sparse import csr_matrix

    features = csr_matrix(
        (np.ones(caps.size), (np.repeat(np.arange(len(caps)), 30), caps.ravel())),
        shape=(len(caps), 2000),
    )
    overlaps = (features @ features.T).toarray() / 30
    i, j = np.tril_indices(len(caps), -1)
    lengths = np.array([len(h) for h in histories])
    last_symbols = np.array([h[-1] for h in histories])
    matched = (lengths[i] == lengths[j]) & (last_symbols[i] == last_symbols[j])
    same = overlaps[i[matched & (qs[i] == qs[j])], j[matched & (qs[i] == qs[j])]]
    diff = overlaps[i[matched & (qs[i] != qs[j])], j[matched & (qs[i] != qs[j])]]
    return {
        "balanced": balanced(hits, qs == 2),
        "strict": float(np.mean(hits)),
        "decode": float(np.mean([decoded[qs == q].mean() for q in range(3)])),
        "last_symbol": balanced(last, qs == 2),
        "equivalent": float(np.mean(same)) if len(same) else None,
        "inequivalent": float(np.mean(diff)) if len(diff) else None,
    }


def dfa_summary(rows):
    out = []
    for name in ["original", "reduced", "frozen_random", "lower_output"]:
        rs = [r for r in rows if r["configuration"].get("name") == name]
        if not rs:
            continue
        for epoch in [0, 10, 50]:
            for split, length in [
                ("train", None),
                ("unseen", None),
                ("long", 12),
                ("long", 20),
                ("long", 40),
            ]:
                ms = [dfa_metrics(r, epoch, split, length) for r in rs]
                out.append(
                    dict(
                        name=name,
                        epoch=epoch,
                        split=split if length is None else f"length{length}",
                        **{k: stats([v[k] for v in ms]) for k in ms[0]},
                    )
                )
    return out


def reuse_table(original):
    rs = [
        r
        for r in original
        if r["configuration"]["study"] == "lexical"
        and r["configuration"]["beta"] == 0.003
    ]
    words = {}
    for r in rs:
        for row in r["extensions"]["successive_unfrozen"]["sessions"]:
            for w in row["words"]:
                words.setdefault(w["word"], []).append(w)
    return [
        {
            "word": w,
            "networks": len(v),
            "prefix_lengths": sorted({r["prefix_length"] for r in v}),
            "suffix_lengths": sorted({r["suffix_length"] for r in v}),
            "prefix_reuse": stats([r["prefix_reuse"] for r in v]),
            "suffix_prepost": stats([r["suffix_prepost"] for r in v]),
        }
        for w, v in sorted(words.items())
    ]


def continuation_audit():
    rows = read(ROOT / "revision/followup_results/runs.json.gz")
    result = []
    for r in rows:
        cfg = r["configuration"]
        if cfg["task"] != "r31" or cfg["automaton"] != "last_symbol":
            continue
        caps = {
            tuple(s): tuple(c)
            for s, c in zip(r["unseen"], r["history"]["50"]["unseen_caps"])
        }
        groups = {}
        for s, c in caps.items():
            if len(s) < 8:
                groups.setdefault((len(s), c), []).append(s)
        pairs = checks = fail = 0
        for hs in groups.values():
            for a, b in itertools.combinations(hs, 2):
                pairs += 1
                for x in "ab":
                    checks += 1
                    fail += caps[a + (x,)] != caps[b + (x,)]
        result.append(
            {
                "seed": cfg["seed"],
                "name": cfg["name"],
                "exact_equal_pairs": pairs,
                "one_symbol_continuation_checks": checks,
                "failures": fail,
            }
        )
    return result


def chain_summary(rows):
    out = {}
    for name in ["original", "reduced", "freeze_learned"]:
        rs = [next(c for c in r["conditions"] if c["name"] == name) for r in rows]
        v = {}
        for word in ["camp", "campus", "campuses"]:
            v[word] = {
                key: stats(
                    [
                        r["accuracy_matrix"][-1][word]["strict"]
                        if key == "clean"
                        else r["final_noise"]["per_label"][word]["strict"]
                        for r in rs
                    ]
                )
                for key in ["clean", "noise"]
            }
        v["base_clean"] = stats(
            [
                np.mean(
                    [r["accuracy_matrix"][-1][w]["strict"] for w in r["base_labels"]]
                )
                for r in rs
            ]
        )
        v["base_noise"] = stats(
            [
                np.mean(
                    [
                        r["final_noise"]["per_label"][w]["strict"]
                        for w in r["base_labels"]
                    ]
                )
                for r in rs
            ]
        )
        v["reuse"] = {
            area: {
                k: stats(
                    [
                        np.mean([s["populations"][area][k] for s in r["sessions"]])
                        for r in rs
                    ]
                )
                for k in ["prefix_reuse", "suffix_prepost", "parent_preservation"]
            }
            for area in ["state", "transition"]
        }
        out[name] = v
    return out


def summarize():
    rows = load()
    original = read(ROOT / "revision/results/runs.json.gz")
    lexical = [r for r in rows if r["configuration"]["task"] == "lexical_group"]
    capacities = [r for r in rows if r["configuration"]["task"] == "capacity"]
    capacity_original = [
        r
        for r in original
        if r["configuration"]["study"] == "capacity"
        and r["configuration"]["q"] == 64
        and r["configuration"]["alphabet"] == 8
        and r["configuration"]["ns"] == 2000
    ]
    cap = {}
    for beta in [0, 0.0001, 0.003]:
        rs = [
            r
            for r in capacities + capacity_original
            if r["configuration"]["beta"] == beta
        ]
        assert len(rs) == 5
        cap[str(beta)] = {
            k: stats([r["state"][k] for r in rs])
            for k in ["accuracy", "strict", "same", "nearest", "margin", "unique"]
        }
    return {
        "lexical": lexical_summary(lexical),
        "capacity": cap,
        "dfa": dfa_summary(
            [r for r in rows if r["configuration"]["task"] == "ends_ab"]
            + read(OUT / "readout_runs.json.gz")
        ),
        "reuse": reuse_table(original),
        "continuation": continuation_audit(),
        "suffix_machine": suffix_machine(
            [r for r in rows if r["configuration"]["task"] == "ends_ab"]
        ),
        "chain": chain_summary(read(OUT / "chain_runs.json.gz")),
    }


def suffix_machine(rows):
    """Post-run structural analysis; use every retained held-out State cap."""
    result = []
    pairs = ["aa", "ab", "ba", "bb"]
    for r in rows:
        c = r["configuration"]
        groups = {pair: set() for pair in pairs}
        for split in ["unseen", "long"]:
            for h, v in zip(r[split], r["history"]["50"][split]):
                groups["".join(h[-2:])].add(tuple(v["state"]))
        stable = all(len(v) == 1 for v in groups.values())
        canonical = (
            {pair: next(iter(v)) for pair, v in groups.items()} if stable else {}
        )
        observed = {
            tuple(h): tuple(v["state"])
            for h, v in zip(r["unseen"], r["history"]["50"]["unseen"])
        }
        checks = failures = 0
        if stable:
            for h in observed:
                if len(h) >= 8:
                    continue
                for token in "ab":
                    checks += 1
                    failures += observed[h + (token,)] != canonical[h[-1] + token]
        result.append(
            {
                "seed": c["seed"],
                "name": c["name"],
                "caps_per_suffix": {k: len(v) for k, v in groups.items()},
                "distinct_caps": len(set.union(*groups.values())),
                "one_cap_per_suffix": stable,
                "distinct_four_states": stable and len(set(canonical.values())) == 4,
                "observed_transition_checks": checks,
                "transition_failures": failures,
                "representative_caps": {k: list(v) for k, v in canonical.items()},
            }
        )
    return result


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 350,
        }
    )


def error(ax, x, items, color, label=None):
    ax.errorbar(
        x,
        [100 * s["mean"] for s in items],
        yerr=[100 * s["sd"] for s in items],
        fmt="o-",
        color=color,
        label=label,
        capsize=3,
        lw=1.5,
        ms=4,
    )


def render(s=None):
    s = s or summarize()
    setup()
    FIG.mkdir(parents=True, exist_ok=True)
    pdf = PdfPages(
        FIG / "reviewer_audit_figures.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )

    def save(fig, name):
        fig.savefig(FIG / (name + ".png"), bbox_inches="tight")
        fig.savefig(
            FIG / (name + ".pdf"),
            bbox_inches="tight",
            metadata={"CreationDate": None, "ModDate": None},
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    names = list(s["lexical"])
    x = np.arange(len(names))
    for ax, key, title in zip(
        axs, ["clean", "noise"], ["a  Clean recognition", "b  20% neuron replacement"]
    ):
        for j, (cohort, label) in enumerate(
            [("base", "Original 28 words"), ("new", "All eight additions")]
        ):
            error(
                ax,
                x + (j - 0.5) * 0.12,
                [s["lexical"][n][cohort + "_" + key] for n in names],
                COLORS[j],
                label,
            )
        ax.set(
            ylim=(-3, 104),
            ylabel="Strict recognition (%)",
            title=title,
            xticks=x,
            xticklabels=["Original", "Core .001", "Freeze trained\ncore", "Output .1"],
        )
    axs[1].legend(loc="lower left", fontsize=8)
    save(fig, "01_retention_controls")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    names = ["0", "0.0001", "0.003"]
    x = np.arange(3)
    for ax, keys, title in [
        (axs[0], ["strict"], "a  Unique-correct state readout"),
        (axs[1], ["same", "nearest"], "b  Stability and competing similarity"),
    ]:
        for j, k in enumerate(keys):
            error(
                ax,
                x,
                [s["capacity"][n][k] for n in names],
                COLORS[j],
                {
                    "strict": "Readout",
                    "same": "Same state across epochs",
                    "nearest": "Most similar rival",
                }[k],
            )
        ax.set(
            xticks=x,
            xticklabels=["Frozen random", ".0001", ".003"],
            ylim=(-3, 104),
            ylabel="Percent",
            title=title,
            xlabel="Core learning rate",
        )
    axs[1].legend(fontsize=8)
    save(fig, "02_capacity_rate")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    splits = ["unseen", "length12", "length20", "length40"]
    x = np.arange(4)
    for j, name in enumerate(["original", "reduced", "frozen_random", "lower_output"]):
        rows = [
            next(
                r
                for r in s["dfa"]
                if r["name"] == name and r["epoch"] == 50 and r["split"] == split
            )
            for split in splits
        ]
        for ax, key in zip(axs, ["balanced", "decode"]):
            error(
                ax,
                x,
                [r[key] for r in rows],
                COLORS[j],
                {
                    "original": "Core .003",
                    "reduced": "Core .0001",
                    "frozen_random": "Frozen random",
                    "lower_output": "Core .003 / Output .1",
                }[name],
            )
    for ax, title in zip(
        axs, ["a  Ends-in-ab classification", "b  Three-state decoding"]
    ):
        ax.set(
            xticks=x,
            xticklabels=["5–8", "12", "20", "40"],
            xlabel="Unseen history length",
            ylim=(-3, 104),
            ylabel="Percent",
            title=title,
        )
    axs[0].plot(
        x,
        [
            100
            * next(r for r in s["dfa"] if r["epoch"] == 50 and r["split"] == sp)[
                "last_symbol"
            ]["mean"]
            for sp in splits
        ],
        ls="--",
        color="#666666",
        label="Last-symbol rule",
    )
    axs[0].axhline(50, ls=":", color="#888888")
    axs[1].axhline(100 / 3, ls=":", color="#888888")
    axs[0].legend(fontsize=7, loc="lower left")
    axs[1].legend(fontsize=7, loc="lower left")
    save(fig, "03_two_symbol_dfa")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    x = np.arange(3)
    for j, name in enumerate(s["chain"]):
        for ax, key in zip(axs, ["clean", "noise"]):
            error(
                ax,
                x + j * 0.04,
                [s["chain"][name][w][key] for w in ["camp", "campus", "campuses"]],
                COLORS[j],
                NAMES[name],
            )
    for ax, title in zip(
        axs, ["a  Final clean recognition", "b  Final noisy recognition"]
    ):
        ax.set(
            xticks=x,
            xticklabels=["camp", "campus", "campuses"],
            ylim=(-3, 104),
            ylabel="Strict recognition (%)",
            title=title,
        )
    axs[1].legend(fontsize=8, loc="lower left")
    save(fig, "04_nested_chain")
    representative = next(
        r for r in s["suffix_machine"] if r["seed"] == 61001 and r["name"] == "original"
    )
    pairs = ["aa", "ab", "ba", "bb"]
    caps = representative["representative_caps"]
    neurons = sorted(set.union(*(set(v) for v in caps.values())))
    binary = np.array([[int(n in caps[p]) for n in neurons] for p in pairs])
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(9, 3.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.5, 1]},
    )
    axs[0].imshow(
        binary, aspect="auto", interpolation="nearest", cmap="Greys", vmin=0, vmax=1
    )
    axs[0].set(
        yticks=range(4),
        yticklabels=pairs,
        xlabel="Recorded neuron ID (union of four caps)",
        title="a  Four observed State populations",
    )
    stride = max(1, len(neurons) // 9)
    axs[0].set_xticks(
        list(range(0, len(neurons), stride)),
        [str(n) for n in neurons[::stride]],
        rotation=45,
    )
    axs[1].axis("off")
    tbl = axs[1].table(
        cellText=[[p[-1] + "a", p[-1] + "b"] for p in pairs],
        rowLabels=pairs,
        colLabels=["Next input a", "Next input b"],
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(0.95, 1.8)
    axs[1].set_title("b  Observed suffix-state transitions", pad=12)
    save(fig, "05_observed_suffix_states")
    pdf.close()
    (OUT / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    return s


if __name__ == "__main__":
    render()
