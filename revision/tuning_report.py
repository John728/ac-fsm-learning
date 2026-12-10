"""Compact summaries and publication figures for the rate/size follow-up."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from revision.report import stats
from revision.tuning import load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "revision/tuning_figures"
COLORS = ["#234E70", "#218C82", "#CB7832", "#AF4343", "#777777"]


def metrics(r):
    last = r["sessions"][-1]
    return {
        "initial_base": r["base"]["strict"],
        "final_all": last["all"]["strict"],
        "final_old": last["old"]["strict"],
        "final_base": last["base"]["strict"],
        "acquisition": np.mean([s["new"]["strict"] for s in r["sessions"]]),
        "final_new": last["new"]["strict"],
        "noisy": r["final_noise"]["strict"],
        "base_noisy": r["initial_noise"]["strict"],
        "epochs": np.mean([s["epochs"] for s in r["sessions"]]),
        "core_epochs": np.mean(
            [
                s.get(
                    "core_epochs",
                    s["epochs"] if r["configuration"]["profile"]["core"] else 0,
                )
                for s in r["sessions"]
            ]
        ),
        "preservation": last["original_preservation"],
    }


def grouped(rows):
    groups = {}
    for r in rows:
        c = r["configuration"]
        key = (
            c["stage"],
            c["profile"]["name"],
            c["length"],
            c["exposure"],
            c["maximum_epochs"],
            c.get("sessions", 10),
        )
        groups.setdefault(key, []).append(r)
    return groups


def summarize(rows):
    out = []
    for (stage, profile, length, exposure, budget, sessions), group in sorted(
        grouped(rows).items()
    ):
        per = [metrics(r) for r in group]
        out.append(
            dict(
                stage=stage,
                profile=profile,
                length=length,
                exposure=exposure,
                maximum_epochs=budget,
                sessions=sessions,
                **{k: stats([v[k] for v in per]) for k in per[0]},
            )
        )
    return out


def table(rows, stage=None):
    summary = summarize(rows)
    print(
        "Stage / setting / length / exposure | n | initial | final all | final base | new/session | noisy | epochs"
    )
    for s in summary:
        if stage and s["stage"] != stage:
            continue
        values = [
            100 * s[k]["mean"]
            for k in ("initial_base", "final_all", "final_base", "acquisition", "noisy")
        ]
        print(
            f"{s['stage']} / {s['profile']} / {s['length']} / {s['exposure']} | {s['final_all']['n']} | "
            + " | ".join(f"{v:.1f}" for v in values)
            + f" | {s['epochs']['mean']:.2f}"
        )


def cohort_matrix(r):
    n = len(r["sessions"]) + 1
    matrix = np.full((n, n), np.nan)
    for j, row in enumerate(r["accuracy_matrix"]):
        for i in range(j + 1):
            labels = (
                [f"b{k}" for k in range(8)]
                if i == 0
                else [f"n{2 * (i - 1)}", f"n{2 * (i - 1) + 1}"]
            )
            matrix[i, j] = np.mean([row[w]["strict"] for w in labels])
    return matrix


def pretty(p):
    names = {
        "baseline": "Original rates",
        "joint_3e-4_0.1": "Core 0.0003; readout 0.10",
        "joint_3e-4_0.03": "Core 0.0003; readout 0.03",
        "joint_inverse": "Inverse rate schedule",
        "joint_geometric": "Geometric rate schedule",
        "core_3e-4": "Core rate 0.0003",
        "core_1e-4": "Core rate 0.0001",
        "core_1e-3": "Core rate 0.001",
        "frozen_random": "Frozen random core",
        "recurrent_4000_joint": "Larger core + lower rates",
        "recurrent_4000": "Larger recurrent areas",
        "dynamic_4000": "Larger dynamic areas",
        "output_4000": "Larger readout",
        "core_inverse": "Inverse core schedule",
        "extension_core_3e-4": "Lower core rate after base",
        "readout_0.1": "Readout rate 0.10",
        "readout_0.03": "Readout rate 0.03",
        "extension_joint_1e-5_0.03": "Post-base core 0.00001; readout 0.03",
        "extension_joint_1e-4_0.03": "Post-base core 0.0001; readout 0.03",
        "extension_inverse_small": "Small post-base inverse schedule",
        "joint_1e-4_0.03": "Core 0.0001; readout 0.03",
        "core_3e-5": "Core rate 0.00003",
        "core_1e-5": "Core rate 0.00001",
        "core_1e-4_inverse": "Inverse core from 0.0001",
        "proportional_4000": "N = 4000, k = 60; original rates",
        "proportional_4000_low": "N = 4000, k = 60; core 0.0001",
    }
    return names.get(p, p)


def condition_label(name, exposure):
    if exposure == "core_stopped":
        return pretty(name) + "; core stop, Output 12"
    return pretty(name) + (
        "; stop on acquisition" if exposure == "stopped" else "; 12 epochs"
    )


def paired_contrasts(rows):
    groups = {}
    for r in rows:
        c = r["configuration"]
        if c["stage"] == "confirmation":
            group = groups.setdefault(
                (c["length"], c["profile"]["name"], c["exposure"]), {}
            )
            group[c["seed"], c["stream_seed"]] = metrics(r)
    result = []
    for key, values in sorted(groups.items()):
        length, name, exposure = key
        references = [(length, "baseline", exposure)] if name != "baseline" else []
        if name == "core_1e-4_inverse":
            references.append((length, "core_1e-4", exposure))
        if exposure == "stopped":
            references.append((length, name, "fixed"))
        for reference in references:
            if reference not in groups:
                continue
            common = sorted(values.keys() & groups[reference].keys())
            result.append(
                {
                    "length": length,
                    "condition": [name, exposure],
                    "reference": list(reference[1:]),
                    **{
                        m: stats(
                            [values[k][m] - groups[reference][k][m] for k in common]
                        )
                        for m in (
                            "final_all",
                            "final_base",
                            "acquisition",
                            "noisy",
                            "epochs",
                        )
                    },
                }
            )
    return result


def lexical_summary():
    from revision.lexical_tuning import load as load_lexical

    groups = {}
    for r in load_lexical():
        groups.setdefault(r["configuration"]["profile"]["name"], []).append(r)
    result = []
    for name, rows in sorted(groups.items()):
        per = []
        for r in rows:
            noise = r["final_noise"]["per_label"]
            per.append(
                {
                    "initial_base": r["base"]["strict"],
                    "final_base": r["sessions"][-1]["base"]["strict"],
                    "final_all": r["sessions"][-1]["all"]["strict"],
                    "extensions": np.mean(
                        [
                            r["accuracy_matrix"][-1][w]["strict"]
                            for w in r["extension_labels"]
                        ]
                    ),
                    "acquisition": np.mean([s["new"]["strict"] for s in r["sessions"]]),
                    "noisy": r["final_noise"]["strict"],
                    "noisy_base": np.mean(
                        [noise[w]["strict"] for w in r["base_labels"]]
                    ),
                    "noisy_extensions": np.mean(
                        [noise[w]["strict"] for w in r["extension_labels"]]
                    ),
                    "preservation": r["sessions"][-1]["original_preservation"],
                }
            )
        result.append(
            {"condition": name, **{m: stats([p[m] for p in per]) for m in per[0]}}
        )
    return result


def save(fig, name, pdf):
    fig.savefig(OUT / (name + ".png"), dpi=350, facecolor="white")
    fig.savefig(
        OUT / (name + ".pdf"),
        facecolor="white",
        metadata={"CreationDate": None, "ModDate": None},
    )
    pdf.savefig(fig, facecolor="white")
    plt.close(fig)


def lexical_figure(rows, summary, names, labels, ticks, filename, pdf):
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.6))
    colors = (COLORS[0], COLORS[1], COLORS[4])
    for i, (name, label, color) in enumerate(zip(names, labels, colors)):
        group = [r for r in rows if r["configuration"]["profile"]["name"] == name]
        assert len(group) == 5
        data = (
            np.array(
                [
                    [r["base"]["strict"]] + [s["base"]["strict"] for s in r["sessions"]]
                    for r in group
                ]
            )
            * 100
        )
        x = np.arange(9)
        axes[0].plot(x, data.mean(0), color=color, label=label)
        axes[0].fill_between(
            x,
            data.mean(0) - data.std(0, ddof=1),
            data.mean(0) + data.std(0, ddof=1),
            color=color,
            alpha=0.14,
            linewidth=0,
        )
        summary_row = next(s for s in summary if s["condition"] == name)
        for ax, metric in ((axes[1], "noisy_base"), (axes[2], "noisy_extensions")):
            ax.bar(
                i,
                summary_row[metric]["mean"] * 100,
                yerr=summary_row[metric]["sd"] * 100,
                color=color,
                capsize=3,
                width=0.65,
            )
    axes[0].set(
        title="A   Original 28 words, clean",
        xlabel="Successive word addition",
        ylabel="Strict recognition (%)",
        xticks=(0, 2, 4, 6, 8),
    )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, loc="outside lower center", ncols=len(names), fontsize=7
    )
    for ax, title in (
        (axes[1], "B   Original words\n20% input corruption"),
        (axes[2], "C   Added words\n20% input corruption"),
    ):
        ax.set(title=title, xticks=range(len(names)), xticklabels=ticks)
    for ax in axes:
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle(
        "Phoneme vocabulary: matched exposure and five fresh paired instances",
        fontsize=10,
    )
    save(fig, filename, pdf)


def render(rows=None):
    rows = load() if rows is None else rows
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "figure.constrained_layout.use": True,
        }
    )
    summary = summarize(rows)
    (ROOT / "revision/tuning_results/summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    (ROOT / "revision/tuning_results/contrasts.json").write_text(
        json.dumps(paired_contrasts(rows), indent=2) + "\n"
    )
    with PdfPages(
        OUT / "continual_tuning_figures.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    ) as pdf:
        screen = [s for s in summary if s["stage"] == "screen"]
        if screen:
            screen.sort(key=lambda x: x["final_all"]["mean"])
            fig, axes = plt.subplots(1, 3, figsize=(9.0, 6.5), sharey=True)
            y = np.arange(len(screen))
            for ax, metric, title in zip(
                axes,
                ("final_all", "acquisition", "noisy"),
                (
                    "A   Final recognition\nClean inputs",
                    "B   New-label acquisition\nPer session",
                    "C   Final recognition\n20% input corruption",
                ),
            ):
                ax.barh(
                    y,
                    [100 * s[metric]["mean"] for s in screen],
                    xerr=[100 * s[metric]["sd"] for s in screen],
                    color=[
                        COLORS[3]
                        if s["profile"] == "baseline"
                        else COLORS[4]
                        if s["profile"] == "frozen_random"
                        else COLORS[0]
                        for s in screen
                    ],
                    alpha=0.85,
                    capsize=2,
                )
                ax.set(xlim=(0, 105), xlabel="Strict recognition (%)", title=title)
                ax.grid(axis="x", alpha=0.15)
            axes[0].set_yticks(y, [pretty(s["profile"]) for s in screen])
            fig.suptitle(
                "Discovery: identical streams, fixed training budget; n = 2 paired instances",
                fontsize=10,
            )
            save(fig, "01_discovery", pdf)
        confirmed = [r for r in rows if r["configuration"]["stage"] == "confirmation"]
        if confirmed:
            keys = list(
                dict.fromkeys(
                    (
                        r["configuration"]["profile"]["name"],
                        r["configuration"]["exposure"],
                    )
                    for r in confirmed
                )
            )
            keys.sort(key=lambda x: (x[0] != "baseline", x))
            fig, axes = plt.subplots(2, 2, figsize=(8.5, 6), sharex=True, sharey=True)
            for col, length in enumerate((6, 20)):
                for j, (name, exposure) in enumerate(keys):
                    group = [
                        r
                        for r in confirmed
                        if r["configuration"]["length"] == length
                        and r["configuration"]["profile"]["name"] == name
                        and r["configuration"]["exposure"] == exposure
                    ]
                    if not group:
                        continue
                    for ax, metric in ((axes[0, col], "all"), (axes[1, col], "base")):
                        data = (
                            np.array(
                                [
                                    [r["base"]["strict"]]
                                    + [s[metric]["strict"] for s in r["sessions"]]
                                    for r in group
                                ]
                            )
                            * 100
                        )
                        x = np.arange(data.shape[1])
                        label = condition_label(name, exposure)
                        ax.plot(
                            x, data.mean(0), color=COLORS[j], label=label, linewidth=1.8
                        )
                        ax.fill_between(
                            x,
                            data.mean(0) - data.std(0, ddof=1),
                            data.mean(0) + data.std(0, ddof=1),
                            color=COLORS[j],
                            alpha=0.14,
                            linewidth=0,
                        )
                axes[0, col].set_title(
                    f"{'A' if col == 0 else 'B'}   Base length {length}"
                )
                axes[1, col].set_xlabel("Addition session (two labels/session)")
            axes[0, 0].set_ylabel("All seen labels (%)")
            axes[1, 0].set_ylabel("Original eight labels (%)")
            for ax in axes.flat:
                ax.set(ylim=(-3, 103), xticks=(0, 2, 4, 6, 8, 10))
                ax.grid(alpha=0.15)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=7)
            fig.suptitle(
                "Independent confirmation: mean ± SD across five paired instances",
                fontsize=10,
            )
            save(fig, "02_confirmation", pdf)
            selected = [s for s in summary if s["stage"] == "confirmation"]
            fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.7))
            names = list(dict.fromkeys((s["profile"], s["exposure"]) for s in selected))
            names.sort(key=lambda x: (x[0] != "baseline", x))
            for j, (name, exp) in enumerate(names):
                g = [
                    s for s in selected if s["profile"] == name and s["exposure"] == exp
                ]
                g.sort(key=lambda s: s["length"])
                label = condition_label(name, exp)
                for ax, metric in zip(axes, ("acquisition", "noisy", "epochs")):
                    factor = 1 if metric == "epochs" else 100
                    means = [s[metric]["mean"] * factor for s in g]
                    sd = [s[metric]["sd"] * factor for s in g]
                    ax.errorbar(
                        [s["length"] + (j - (len(names) - 1) / 2) * 0.8 for s in g],
                        means,
                        yerr=sd,
                        marker="o",
                        linestyle="-",
                        color=COLORS[j],
                        capsize=3,
                        label=label,
                    )
            for ax, title in zip(
                axes,
                (
                    "A   New-label acquisition\nPer session",
                    "B   Final recognition\n20% input corruption",
                    "C   Training exposure",
                ),
            ):
                ax.set_title(title)
                ax.set(xticks=(6, 20), xlabel="Base sequence length")
                ax.grid(alpha=0.15)
            axes[0].set(ylabel="Strict recognition (%)", ylim=(-3, 103))
            axes[1].set(ylim=(-3, 103))
            axes[2].set_ylabel("Mean epochs per addition session")
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=7)
            save(fig, "03_tradeoffs", pdf)
            # Principal exposure/rate comparisons; every cohort, shared color scale.
            cohort_keys = [
                k
                for k in keys
                if k
                in (
                    ("baseline", "fixed"),
                    ("core_1e-4", "stopped"),
                    ("core_1e-4_inverse", "stopped"),
                )
            ]
            fig, axes = plt.subplots(
                len(cohort_keys), 2, figsize=(8, 2.45 * len(cohort_keys)), squeeze=False
            )
            for i, (name, exp) in enumerate(cohort_keys):
                for j, length in enumerate((6, 20)):
                    g = [
                        r
                        for r in confirmed
                        if r["configuration"]["length"] == length
                        and r["configuration"]["profile"]["name"] == name
                        and r["configuration"]["exposure"] == exp
                    ]
                    ax = axes[i, j]
                    if not g:
                        ax.set_visible(False)
                        continue
                    mats = np.array([cohort_matrix(r) for r in g])
                    valid = np.isfinite(mats)
                    m = np.divide(
                        np.nansum(mats, axis=0),
                        valid.sum(0),
                        out=np.full(mats.shape[1:], np.nan),
                        where=valid.sum(0) > 0,
                    )
                    im = ax.imshow(
                        m * 100,
                        origin="upper",
                        vmin=0,
                        vmax=100,
                        cmap="cividis",
                        aspect="auto",
                    )
                    compact_title = {
                        "baseline": "Original, 12 epochs",
                        "core_1e-4": "Constant reduced rate",
                        "core_1e-4_inverse": "Inverse reduced rate",
                    }[name]
                    ax.set(
                        title=f"{compact_title}; L = {length}",
                        xlabel="Session",
                        ylabel="Introduction cohort",
                        xticks=(0, 5, 10),
                        yticks=(0, 5, 10),
                    )
            fig.colorbar(
                im, ax=list(axes.flat), shrink=0.8, label="Strict recognition (%)"
            )
            save(fig, "04_cohort_retention", pdf)
        stress = [r for r in rows if r["configuration"]["stage"] == "stress"]
        if stress:
            fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.5), sharex=True, sharey=True)
            for j, length in enumerate((6, 20)):
                group = [r for r in stress if r["configuration"]["length"] == length]
                if not group:
                    continue
                for ax, metric in zip(axes, ("all", "base", "new")):
                    data = (
                        np.array(
                            [
                                [r["base"]["strict"]]
                                + [s[metric]["strict"] for s in r["sessions"]]
                                for r in group
                            ]
                        )
                        * 100
                    )
                    x = np.arange(data.shape[1])
                    ax.plot(
                        x, data.mean(0), color=COLORS[j], label=f"Base length {length}"
                    )
                    ax.fill_between(
                        x,
                        data.mean(0) - data.std(0, ddof=1),
                        data.mean(0) + data.std(0, ddof=1),
                        color=COLORS[j],
                        alpha=0.14,
                        linewidth=0,
                    )
            for ax, title in zip(
                axes,
                (
                    "A   All seen labels",
                    "B   Original eight labels",
                    "C   Current additions",
                ),
            ):
                ax.set(
                    title=title,
                    xlabel="Addition session",
                    ylim=(-3, 103),
                    xticks=(0, 5, 10, 15, 20),
                )
                ax.grid(alpha=0.15)
            axes[0].set_ylabel("Strict recognition (%)")
            axes[0].legend(loc="lower left")
            fig.suptitle(
                "Selected schedule: independent twenty-session continuation (48 final labels)",
                fontsize=10,
            )
            save(fig, "05_twenty_sessions", pdf)
        from revision.lexical_tuning import load as load_lexical

        lexical = load_lexical()
        if len(lexical) == 25:
            lex_summary = lexical_summary()
            (ROOT / "revision/tuning_results/lexical_summary.json").write_text(
                json.dumps(lex_summary, indent=2) + "\n"
            )
            lexical_figure(
                lexical,
                lex_summary,
                (
                    "lexical_original",
                    "lexical_post_base_inverse",
                    "lexical_frozen_random",
                ),
                (
                    "Original rate",
                    "Aggressive inverse after base",
                    "Frozen random core",
                ),
                ("Original", "Inverse\nafter base", "Frozen\nrandom"),
                "06_phoneme_rate_schedule",
                pdf,
            )
            lexical_figure(
                lexical,
                lex_summary,
                ("lexical_moderate_original", "lexical_moderate_core_1e-3"),
                ("Original rate 0.003", "Moderate rate 0.001 after base"),
                ("Original", "Moderate\nafter base"),
                "07_phoneme_moderate_rate",
                pdf,
            )
    return summary


if __name__ == "__main__":
    rows = load()
    table(rows)
    render(rows)
