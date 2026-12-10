"""Paper figures and numerical summaries from completed reviewer-study results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision/figures"
BLUE = "#234E70"
TEAL = "#218C82"
ORANGE = "#CB7832"
RED = "#AF4343"
GRAY = "#6F7681"
COLORS = {"learned": BLUE, "random": GRAY, "consolidated": ORANGE}
PACK = None
LABELS = {
    "learned": "Plastic core",
    "random": "Random core",
    "consolidated": "Core frozen after base",
}


def load():
    out = {k: [] for k in ("capacity", "continual", "lexical", "reuse")}
    from revision.storage import all_runs

    for d in all_runs():
        cfg = d["configuration"]
        if cfg.get("study") in out:
            out[cfg["study"]].append(d)
    return out


def stats(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return {
        "n": len(x),
        "mean": float(x.mean()) if len(x) else None,
        "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "ci95_halfwidth": float(
            t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        )
        if len(x) > 1
        else None,
    }


def grouped(rows, key):
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def cohort_matrix(run):
    raw = run["accuracy_matrix"]
    m = np.full((11, 11), np.nan)
    for session, row in enumerate(raw):
        for cohort in range(session + 1):
            labels = (
                [f"b{i}" for i in range(8)]
                if cohort == 0
                else [f"n{2 * (cohort - 1)}", f"n{2 * (cohort - 1) + 1}"]
            )
            m[cohort, session] = np.mean([row[x] for x in labels])
    return m


def forgetting(run):
    m = cohort_matrix(run)
    return float(np.mean([np.nanmax(m[j]) - m[j, -1] for j in range(10)]))


def summarize(data):
    result = {
        "completed_runs": {k: len(v) for k, v in data.items()},
        "capacity": [],
        "continual": [],
        "lexical": [],
        "noise": [],
        "edits": [],
        "reuse": {},
    }
    for key, rows in grouped(
        data["capacity"],
        lambda r: tuple(r["configuration"][k] for k in ("q", "alphabet", "ns", "beta")),
    ).items():
        q, a, ns, beta = key
        result["capacity"].append(
            dict(
                q=q,
                alphabet=a,
                ns=ns,
                beta=beta,
                **{
                    m: stats([r["state"][m] for r in rows])
                    for m in (
                        "accuracy",
                        "strict",
                        "fractional",
                        "same",
                        "nearest",
                        "margin",
                        "unique",
                    )
                },
                terminal=stats([r["terminal"]["accuracy"] for r in rows]),
                initial_strict=stats([r["initial_state"]["strict"] for r in rows]),
                transition_strict=stats([r["transition"]["strict"] for r in rows]),
            )
        )
    for key, rows in grouped(
        data["continual"],
        lambda r: (r["configuration"]["length"], r["configuration"]["control"]),
    ).items():
        length, control = key
        result["continual"].append(
            {
                "length": length,
                "control": control,
                "base": stats([r["base"]["accuracy"] for r in rows]),
                "final_old": stats(
                    [r["sessions"][-1]["old"]["accuracy"] for r in rows]
                ),
                "final_base": stats(
                    [
                        np.mean([r["accuracy_matrix"][-1][f"b{i}"] for i in range(8)])
                        for r in rows
                    ]
                ),
                "base_change": stats(
                    [
                        np.mean(
                            [
                                r["accuracy_matrix"][-1][f"b{i}"]
                                - r["accuracy_matrix"][0][f"b{i}"]
                                for i in range(8)
                            ]
                        )
                        for r in rows
                    ]
                ),
                "final_new": stats(
                    [r["sessions"][-1]["new"]["accuracy"] for r in rows]
                ),
                "final_all": stats(
                    [r["sessions"][-1]["all"]["accuracy"] for r in rows]
                ),
                "forgetting": stats([forgetting(r) for r in rows]),
                "original_preservation": stats(
                    [r["sessions"][-1]["original_preservation"] for r in rows]
                ),
                "prefix_reuse": stats(
                    [r["sessions"][-1]["prefix_reuse"] for r in rows]
                ),
                "prefix_count": stats(
                    [r["sessions"][-1]["prefix_count"] for r in rows]
                ),
                "distinct_fraction": stats(
                    [
                        r["sessions"][-1]["distinct_states"]
                        / r["sessions"][-1]["prefix_count"]
                        for r in rows
                    ]
                ),
            }
        )
    for beta, rows in grouped(
        data["lexical"], lambda r: r["configuration"]["beta"]
    ).items():
        for protocol in ("successive_unfrozen", "successive_gated", "batch_unfrozen"):
            last = [r["extensions"][protocol]["sessions"][-1] for r in rows]
            result["lexical"].append(
                {
                    "beta": beta,
                    "protocol": protocol,
                    "base": stats([r["base"]["accuracy"] for r in rows]),
                    "retention": stats([x["base_retention"]["accuracy"] for x in last]),
                    "old": stats([x["old"]["accuracy"] for x in last]),
                    "acquisition": stats([x["new"]["accuracy"] for x in last]),
                    "all_extension_recognition": stats(
                        [
                            (
                                (x["candidate_count"] - len(x["words"]))
                                * x["old"]["accuracy"]
                                + len(x["words"]) * x["new"]["accuracy"]
                                - 28 * x["base_retention"]["accuracy"]
                            )
                            / 8
                            for x in last
                        ]
                    ),
                    "preservation": stats([x["preservation"] for x in last]),
                }
            )
        for rho in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            for mode in ("erasure", "random", "mixture"):
                selected = [
                    next(n for n in r["noise"] if n["rho"] == rho and n["mode"] == mode)
                    for r in rows
                ]
                result["noise"].append(
                    {
                        "beta": beta,
                        "rho": rho,
                        "mode": mode,
                        "accuracy": stats([n["correct"] for n in selected]),
                        "overlap": stats([n["overlap"] for n in selected]),
                        "strict": stats([n["strict"] for n in selected]),
                        "ties": stats([n["tie"] for n in selected]),
                    }
                )
        for kind in ("deletion", "substitution", "insertion"):
            result["edits"].append(
                {
                    "beta": beta,
                    "kind": kind,
                    "neural": stats([r["edits"][kind]["neural"] for r in rows]),
                    "trie": stats([r["edits"][kind]["trie"] for r in rows]),
                    "ceiling": stats(
                        [r["edits"][kind]["channel_ceiling"] for r in rows]
                    ),
                    "neural_ties": stats(
                        [r["edits"][kind]["ties_neural"] for r in rows]
                    ),
                    "trie_ties": stats([r["edits"][kind]["ties_trie"] for r in rows]),
                }
            )
    for condition in ("established", "unfamiliar"):
        rows = [
            next(x for x in r["conditions"] if x["condition"] == condition)
            for r in data["reuse"]
        ]

        def acquisition(row):
            return next((v["epoch"] for v in row["curve"] if v["clean"] == 1), 17)

        result["reuse"][condition] = {
            "first_clean_acquisition_censored17": stats([acquisition(r) for r in rows]),
            "noisy_epoch1": stats([r["curve"][0]["noisy"] for r in rows]),
            "noisy_epoch16": stats([r["curve"][-1]["noisy"] for r in rows]),
            "old_retention": stats([r["retention"]["accuracy"] for r in rows]),
        }
    # Paired effect, independent graph/network instances are the sampling units.
    effects = []
    for r in data["reuse"]:
        w = next(x for x in r["conditions"] if x["condition"] == "established")
        c = next(x for x in r["conditions"] if x["condition"] == "unfamiliar")
        effects.append(w["curve"][-1]["noisy"] - c["curve"][-1]["noisy"])
    result["reuse"]["paired_final_noisy_advantage"] = stats(effects)
    result["capacity_size_pairs"] = []
    baseline = {
        r["configuration"]["seed"]: r
        for r in data["capacity"]
        if r["configuration"]["q"] == 64
        and r["configuration"]["alphabet"] == 8
        and r["configuration"]["ns"] == 2000
        and r["configuration"]["beta"] == 0.003
    }
    for size in (4000, 8000):
        larger = {
            r["configuration"]["seed"]: r
            for r in data["capacity"]
            if r["configuration"]["q"] == 64
            and r["configuration"]["alphabet"] == 8
            and r["configuration"]["ns"] == size
            and r["configuration"]["beta"] == 0.003
        }
        seeds = sorted(set(baseline) & set(larger))
        result["capacity_size_pairs"].append(
            {
                "state_neurons": size,
                "unique_correct_change": stats(
                    [
                        larger[k]["state"]["strict"] - baseline[k]["state"]["strict"]
                        for k in seeds
                    ]
                ),
            }
        )
    result["exposure"] = []
    for length in (6, 20):
        fixed = {
            r["configuration"]["seed"]: r
            for r in data["continual"]
            if r["configuration"]["control"] == "learned"
            and r["configuration"]["length"] == length
        }
        stopped = {
            r["configuration"]["seed"]: r
            for r in data["continual"]
            if r["configuration"]["control"] == "acquisition_stopped"
            and r["configuration"]["length"] == length
        }
        seeds = sorted(set(fixed) & set(stopped))

        def base_score(r):
            return np.mean([r["accuracy_matrix"][-1][f"b{i}"] for i in range(8)])

        result["exposure"].append(
            {
                "length": length,
                "paired_base_gain": stats(
                    [base_score(stopped[k]) - base_score(fixed[k]) for k in seeds]
                ),
                "confirmation_base_gain": stats(
                    [
                        base_score(stopped[k]) - base_score(fixed[k])
                        for k in seeds
                        if k != 41100
                    ]
                ),
                "paired_old_gain": stats(
                    [
                        stopped[k]["sessions"][-1]["old"]["accuracy"]
                        - fixed[k]["sessions"][-1]["old"]["accuracy"]
                        for k in seeds
                    ]
                ),
                "mean_epochs": stats(
                    [
                        np.mean([v["epochs"] for v in stopped[k]["sessions"]])
                        for k in seeds
                    ]
                ),
            }
        )
    return result


def setup():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 140,
            "savefig.dpi": 350,
        }
    )
    OUT.mkdir(exist_ok=True, parents=True)


def panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left", fontweight="bold", pad=7)
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.set_axisbelow(True)


def curve(ax, x, values, label, color, ls="-", scale=100, marker="o"):
    a = np.asarray(values, dtype=float) * scale
    if not len(a):
        return
    mean = np.nanmean(a, axis=0)
    sd = np.nanstd(a, axis=0, ddof=1) if len(a) > 1 else np.zeros(len(x))
    ax.plot(x, mean, ls, color=color, marker=marker, markersize=3, label=label)
    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.12, linewidth=0)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04)
    if PACK is not None:
        PACK.savefig(fig, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def capacity_figure(rows):
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), layout="constrained")
    a, b, c, d = axes.ravel()
    for beta, color, label in [
        (0.003, BLUE, "Plastic core"),
        (0.0, GRAY, "Random core"),
    ]:
        rs = [
            r
            for r in rows
            if r["configuration"]["ns"] == 2000
            and r["configuration"]["alphabet"] == 8
            and r["configuration"]["beta"] == beta
        ]
        xs = sorted({r["configuration"]["q"] for r in rs})
        vals = [
            [
                next(
                    r
                    for r in rs
                    if r["configuration"]["seed"] == seed
                    and r["configuration"]["q"] == q
                )["state"]["accuracy"]
                for q in xs
            ]
            for seed in sorted({r["configuration"]["seed"] for r in rs})
            if all(
                any(
                    r["configuration"]["seed"] == seed and r["configuration"]["q"] == q
                    for r in rs
                )
                for q in xs
            )
        ]
        curve(a, xs, vals, label, color)
        rs = [
            r
            for r in rows
            if r["configuration"]["q"] == 64
            and r["configuration"]["alphabet"] == 8
            and r["configuration"]["beta"] == beta
        ]
        xs = sorted({r["configuration"]["ns"] for r in rs})
        vals = [
            [
                next(
                    r
                    for r in rs
                    if r["configuration"]["seed"] == seed
                    and r["configuration"]["ns"] == n
                )["state"]["strict"]
                for n in xs
            ]
            for seed in sorted({r["configuration"]["seed"] for r in rs})
            if all(
                any(
                    r["configuration"]["seed"] == seed and r["configuration"]["ns"] == n
                    for r in rs
                )
                for n in xs
            )
        ]
        if xs:
            curve(b, xs, vals, "State, plastic" if beta else "State, random", color)
    rs = [
        r
        for r in rows
        if r["configuration"]["q"] == 64
        and r["configuration"]["alphabet"] == 8
        and r["configuration"]["beta"] == 0.003
    ]
    xs = sorted({r["configuration"]["ns"] for r in rs})
    vals = [
        [
            next(
                r
                for r in rs
                if r["configuration"]["seed"] == seed and r["configuration"]["ns"] == n
            )["transition"]["strict"]
            for n in xs
        ]
        for seed in sorted({r["configuration"]["seed"] for r in rs})
        if all(
            any(
                r["configuration"]["seed"] == seed and r["configuration"]["ns"] == n
                for r in rs
            )
            for n in xs
        )
    ]
    if xs:
        curve(b, xs, vals, "Transition, plastic", TEAL, "--", marker="^")
    rs = [
        r
        for r in rows
        if r["configuration"]["ns"] == 2000
        and r["configuration"]["alphabet"] == 8
        and r["configuration"]["beta"] == 0.003
    ]
    xs = sorted({r["configuration"]["q"] for r in rs})
    for metric, col, lab in [
        ("same", BLUE, "Same state"),
        ("nearest", RED, "Nearest rival"),
        ("margin", ORANGE, "Margin"),
    ]:
        vals = [
            [
                next(
                    r
                    for r in rs
                    if r["configuration"]["seed"] == seed
                    and r["configuration"]["q"] == q
                )["state"][metric]
                for q in xs
            ]
            for seed in sorted({r["configuration"]["seed"] for r in rs})
            if all(
                any(
                    r["configuration"]["seed"] == seed and r["configuration"]["q"] == q
                    for r in rs
                )
                for q in xs
            )
        ]
        curve(c, xs, vals, lab, col, scale=1)
    for beta, col, lab in [(0.003, BLUE, "Plastic core"), (0.0, GRAY, "Random core")]:
        rs = [
            r
            for r in rows
            if r["configuration"]["q"] == 32
            and r["configuration"]["ns"] == 2000
            and r["configuration"]["beta"] == beta
        ]
        xs = sorted({r["configuration"]["alphabet"] for r in rs})
        vals = [
            [
                next(
                    r
                    for r in rs
                    if r["configuration"]["seed"] == seed
                    and r["configuration"]["alphabet"] == q
                )["state"]["strict"]
                for q in xs
            ]
            for seed in sorted({r["configuration"]["seed"] for r in rs})
            if all(
                any(
                    r["configuration"]["seed"] == seed
                    and r["configuration"]["alphabet"] == q
                    for r in rs
                )
                for q in xs
            )
        ]
        curve(d, xs, vals, lab, col)
    for ax, letter, title in zip(
        (a, b, c, d),
        "abcd",
        (
            "State readability",
            "State-size intervention, Q=64",
            "Stability and separation",
            "Alphabet intervention, Q=32",
        ),
    ):
        panel(ax, letter, title)
        ax.legend(frameon=False)
    a.set(
        xlabel="States Q (root included)",
        ylabel="State accuracy (%)",
        ylim=(-2, 103),
        xticks=[8, 16, 32, 48, 64],
    )
    b.set(
        xlabel="State neurons",
        ylabel="Unique-correct readout (%)",
        ylim=(-2, 103),
        xticks=[2000, 4000, 8000],
    )
    c.set(
        xlabel="States Q (root included)",
        ylabel="Normalized overlap",
        ylim=(-0.03, 1.03),
        xticks=[8, 16, 32, 48, 64],
    )
    d.set(
        xlabel="Alphabet size",
        ylabel="Unique-correct readout (%)",
        ylim=(-2, 103),
        xticks=[2, 4, 8, 16],
    )
    save(fig, "01_capacity")


def continual_figure(rows):
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.5), layout="constrained")
    a, b, c, d = axes.ravel()
    x = np.arange(1, 11)
    for length, ax in [(6, a), (20, b)]:
        for control, color in COLORS.items():
            rs = [
                r
                for r in rows
                if r["configuration"]["length"] == length
                and r["configuration"]["control"] == control
            ]
            if rs:
                curve(
                    ax,
                    x,
                    [[s["old"]["accuracy"] for s in r["sessions"]] for r in rs],
                    LABELS[control],
                    color,
                )
        rs = [
            r
            for r in rows
            if r["configuration"]["length"] == length
            and r["configuration"]["control"] == "learned"
        ]
        if rs:
            curve(
                ax,
                x,
                [[s["new"]["accuracy"] for s in r["sessions"]] for r in rs],
                "New: plastic core",
                TEAL,
                "--",
            )
        ax.set(
            xlabel="Learning session",
            ylabel="Recognition (%)",
            ylim=(-2, 103),
            xticks=[1, 3, 5, 7, 10],
        )
        ax.legend(frameon=False)
    for length, col in [(6, BLUE), (20, RED)]:
        rs = [
            r
            for r in rows
            if r["configuration"]["length"] == length
            and r["configuration"]["control"] == "learned"
        ]
        if rs:
            curve(
                c,
                x,
                [[s["original_preservation"] for s in r["sessions"]] for r in rs],
                f"Base length {length}",
                col,
                scale=1,
            )
    rs = [
        r
        for r in rows
        if r["configuration"]["length"] == 6
        and r["configuration"]["control"] == "learned"
    ]
    if rs:
        mats = np.array([cohort_matrix(r) for r in rs])
        m = np.full((11, 11), np.nan)
        for i in range(11):
            m[i, i:] = mats[:, i, i:].mean(axis=0)
        im = d.imshow(m, vmin=0, vmax=1, cmap="cividis", aspect="auto", origin="upper")
        fig.colorbar(im, ax=d, label="Recognition", fraction=0.045, pad=0.02)
    d.grid(False)
    d.set(
        xlabel="Learning session",
        ylabel="Introduction session",
        xticks=[0, 5, 10],
        yticks=[0, 5, 10],
    )
    c.set(
        xlabel="Learning session", ylabel="Old-trajectory overlap", ylim=(-0.02, 1.03)
    )
    c.legend(frameon=False)
    for ax, l, title in zip(
        (a, b, c, d),
        "abcd",
        (
            "Successive acquisition: base length 6",
            "Successive acquisition: base length 20",
            "Preservation since each introduction",
            "Cohort accuracy: base length 6",
        ),
    ):
        panel(ax, l, title)
    d.grid(False)
    save(fig, "02_successive_learning")


def lexical_figure(rows):
    rows = [r for r in rows if r["configuration"]["beta"] == 0.003]
    if not rows:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")
    x = np.arange(1, 9)
    for prot, col, lab in [
        ("successive_unfrozen", BLUE, "Plastic throughout"),
        ("successive_gated", ORANGE, "Oracle prefix gating"),
    ]:
        curve(
            a,
            x,
            [
                [
                    s["base_retention"]["accuracy"]
                    for s in r["extensions"][prot]["sessions"]
                ]
                for r in rows
            ],
            lab,
            col,
        )
        curve(
            a,
            x,
            [
                [s["new"]["accuracy"] for s in r["extensions"][prot]["sessions"]]
                for r in rows
            ],
            lab + ": acquisition",
            col,
            "--",
            marker=None,
        )
    words = [
        "cats",
        "candy",
        "campus",
        "dollar",
        "learner",
        "learning",
        "news",
        "phoneme",
    ]
    for metric, col, lab in [
        ("prefix_reuse", TEAL, "Established prefix"),
        ("suffix_prepost", ORANGE, "Suffix: before vs after"),
    ]:
        vals = []
        for r in rows:
            lookup = {
                w["word"]: w
                for s in r["extensions"]["successive_unfrozen"]["sessions"]
                for w in s["words"]
            }
            vals.append([lookup[w][metric] for w in words])
        curve(b, np.arange(8), vals, lab, col, scale=1)
    a.set(xlabel="Extension session", ylabel="Recognition (%)", ylim=(-2, 103))
    a.legend(frameon=False)
    b.set(
        xticks=np.arange(8),
        xticklabels=words,
        ylabel="Neuronal overlap",
        ylim=(-0.03, 1.03),
    )
    b.tick_params(axis="x", rotation=40)
    b.legend(frameon=False)
    panel(a, "a", "Successive word learning")
    panel(b, "b", "Measured population reuse")
    save(fig, "03_phoneme_extensions")


def noise_figure(rows):
    if not rows:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")
    x = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for beta, mode, col, lab, ls in [
        (0.003, "random", BLUE, "Plastic: random", "-"),
        (0.003, "mixture", RED, "Plastic: competing", "--"),
        (0.003, "erasure", ORANGE, "Plastic: erasure", ":"),
        (0.0, "random", GRAY, "Random core", "-."),
    ]:
        rs = [r for r in rows if r["configuration"]["beta"] == beta]
        if not rs:
            continue
        vals = [
            [
                next(n for n in r["noise"] if n["rho"] == v and n["mode"] == mode)[
                    "correct"
                ]
                for v in x
            ]
            for r in rs
        ]
        curve(a, x, vals, lab, col, ls)
        vals = [
            [
                next(n for n in r["noise"] if n["rho"] == v and n["mode"] == mode)[
                    "overlap"
                ]
                for v in x
            ]
            for r in rs
        ]
        curve(b, x, vals, lab, col, ls, scale=1)
    a.set(
        xlabel="Corrupted neuron fraction",
        ylabel="Word recognition (%)",
        ylim=(-2, 103),
    )
    b.set(
        xlabel="Corrupted neuron fraction",
        ylabel="Canonical State overlap",
        ylim=(-0.02, 1.03),
    )
    for ax, l, title in [
        (a, "a", "Behaviour under paired corruption"),
        (b, "b", "Similarity to the clean trajectory"),
    ]:
        panel(ax, l, title)
        ax.legend(frameon=False)
    save(fig, "04_population_robustness")


def edits_figure(rows):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(3.5, 3.05), layout="constrained")
    kinds = ["deletion", "substitution", "insertion"]
    x = np.arange(3)
    width = 0.22
    for offset, beta, key, col, lab in [
        (-1, 0.003, "neural", BLUE, "Plastic core"),
        (0, 0.0, "neural", GRAY, "Random core"),
        (1, 0.003, "trie", TEAL, "Edit-distance lexicon"),
    ]:
        rs = [r for r in rows if r["configuration"]["beta"] == beta]
        if not rs:
            continue
        v = np.array([[r["edits"][k][key] * 100 for k in kinds] for r in rs])
        mean = v.mean(axis=0)
        sd = v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros(3)
        ax.bar(
            x + offset * width,
            mean,
            width,
            color=col,
            label=lab,
            yerr=sd,
            error_kw={"linewidth": 0.7, "capsize": 2},
        )
    rs = [r for r in rows if r["configuration"]["beta"] == 0.003]
    if rs:
        ax.scatter(
            x,
            [rs[0]["edits"][k]["channel_ceiling"] * 100 for k in kinds],
            marker="_",
            s=130,
            color="black",
            label="Channel ceiling",
            zorder=5,
        )
    ax.set(
        xticks=x,
        xticklabels=["Deletion", "Substitution", "Insertion"],
        ylabel="Expected word accuracy (%)",
        ylim=(0, 105),
    )
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncol=2,
        fontsize=6.4,
        columnspacing=0.9,
        handlelength=1.5,
    )
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    save(fig, "05_whole_phoneme_errors")


def reuse_figure(rows):
    if not rows:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    x = np.arange(1, 17)
    for name, col, lab in [
        ("established", BLUE, "Established prefix"),
        ("unfamiliar", ORANGE, "Unfamiliar prefix"),
    ]:
        selected = [
            next(r for r in run["conditions"] if r["condition"] == name) for run in rows
        ]
        curve(a, x, [[r["clean"] for r in row["curve"]] for row in selected], lab, col)
        curve(b, x, [[r["noisy"] for r in row["curve"]] for row in selected], lab, col)
    for ax, l, title in [
        (a, "a", "Acquisition of the new terminal label"),
        (b, "b", "New-word recognition at 20% corruption"),
    ]:
        panel(ax, l, title)
        ax.set(
            xlabel="Training presentations", ylabel="Recognition (%)", ylim=(-2, 103)
        )
        ax.legend(frameon=False)
    save(fig, "06_functional_reuse")


def schedule_figure(rows):
    stopped = [
        r for r in rows if r["configuration"]["control"] == "acquisition_stopped"
    ]
    if not stopped:
        return
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.85), layout="constrained")
    x = np.arange(1, 11)
    for length, col in [(6, BLUE), (20, ORANGE)]:
        for control, ls, lab in [
            ("learned", "--", "12 epochs"),
            ("acquisition_stopped", "-", "Stop on acquisition"),
        ]:
            rs = [
                r
                for r in rows
                if r["configuration"]["control"] == control
                and r["configuration"]["length"] == length
            ]
            if rs:
                curve(
                    a,
                    x,
                    [
                        [
                            np.mean([row[f"b{i}"] for i in range(8)])
                            for row in r["accuracy_matrix"][1:]
                        ]
                        for r in rs
                    ],
                    f"L={length}: {lab}",
                    col,
                    ls,
                )
                curve(
                    b,
                    x,
                    [[s["old"]["accuracy"] for s in r["sessions"]] for r in rs],
                    f"L={length}: {lab}",
                    col,
                    ls,
                )
        rs = [r for r in stopped if r["configuration"]["length"] == length]
        if rs:
            curve(
                c,
                x,
                [[s["epochs"] for s in r["sessions"]] for r in rs],
                f"Base length {length}",
                col,
                scale=1,
            )
    panel(a, "a", "Original base vocabulary")
    panel(b, "b", "All earlier sequences")
    panel(c, "c", "Training exposure")
    for ax in (a, b):
        ax.set(
            xlabel="Learning session",
            ylabel="Recognition (%)",
            ylim=(-2, 103),
            xticks=[1, 5, 10],
        )
    c.set(
        xlabel="Learning session",
        ylabel="Epochs (maximum 12)",
        ylim=(0, 12.5),
        xticks=[1, 5, 10],
    )
    c.legend(frameon=False)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "07_exposure_followup")


def population_example_figure():
    path = ROOT / "revision/results/campus_populations.npz"
    if not path.exists():
        return
    with np.load(path) as d:
        fig, axes = plt.subplots(2, 1, figsize=(3.5, 5.4), layout="constrained")
        labels = [
            "/K/",
            "/K AE/",
            "/K AE M/",
            "/K AE M P/",
            "/K AE M P AH/",
            "/K AE M P AH S/",
            "Output: camp",
            "Output: campus",
        ]
        for ax, stage, letter in zip(axes, ("before", "after"), "ab"):
            values = d[stage]
            im = ax.imshow(values, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
            for (i, j), value in np.ndenumerate(values):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.7,
                    color="white" if value > 0.55 else "black",
                )
            ax.set(
                xticks=range(6),
                xticklabels=["K", "AE", "M", "P", "AH", "S"],
                yticks=range(8),
                yticklabels=labels,
                xlabel="Presented phoneme",
            )
            ax.axhline(5.5, color="gray", ls="--", lw=0.8)
            ax.axvline(3.5, color=RED, ls=":", lw=0.8)
            ax.set_title(
                f"({letter}) {stage.capitalize()} campus acquisition",
                loc="left",
                fontweight="bold",
                pad=6,
            )
        fig.colorbar(
            im,
            ax=axes,
            label="State-reference / Output-target overlap",
            fraction=0.04,
            pad=0.02,
        )
        save(fig, "08_recorded_populations")


def render_all(data):
    from matplotlib.backends.backend_pdf import PdfPages

    global PACK
    setup()
    with PdfPages(OUT / "paper_figures.pdf") as pack:
        PACK = pack
        for function, key in [
            (capacity_figure, "capacity"),
            (continual_figure, "continual"),
            (lexical_figure, "lexical"),
            (noise_figure, "lexical"),
            (edits_figure, "lexical"),
            (reuse_figure, "reuse"),
            (schedule_figure, "continual"),
        ]:
            function(data[key])
        population_example_figure()
    PACK = None


if __name__ == "__main__":
    d = load()
    s = summarize(d)
    (ROOT / "revision/results/summary.json").write_text(json.dumps(s, indent=2) + "\n")
    render_all(d)
    print(json.dumps(s["completed_runs"]))
