"""Manuscript PDFs with the original page boxes and axes measured in PDF points."""

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "revision/results"
BLUE, GREEN, RED, ORANGE, GREY = "#1e3a8a", "#15803d", "#b91c1c", "#d97706", "#64748b"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "axes.axisbelow": True,
    "legend.fontsize": 9,
    "legend.handlelength": 2,
    "legend.handletextpad": 0.7,
    "legend.edgecolor": "#cbd5e1",
    "legend.framealpha": 0.95,
    "pdf.fonttype": 42,
    "mathtext.fontset": "cm",
    "savefig.bbox": None,
}


def page(w, h):
    return plt.figure(figsize=(w / 72, h / 72), layout="none")


def panel(fig, x, y, w, h):
    width, height = fig.get_size_inches() * 72
    return fig.add_axes([x / width, y / height, w / width, h / height])


def series(ax, x, values, label, color, fmt="o-", lw=2):
    y, sd = np.asarray(values).T
    ax.plot(x, y, fmt, color=color, label=label, ms=5.5, lw=lw)
    ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.15)
    ax.grid(ls=":", alpha=0.7)


def three_panels(*, compact=False):
    """Use Figure 2 geometry, with an optional shorter height for page limits."""
    if compact:
        fig = page(424.771375, 583.748875)
        return fig, [panel(fig, 47.059375, y, 370.512, 113) for y in (445, 250, 55)]
    fig = page(486.980875, 1052.596715)
    axes = [
        panel(fig, 47.996875, y, 399.168, 249.836269)
        for y in [777.560446, 420.294580, 63.028715]
    ]
    return fig, axes


def panel_legends(axes, *, compact=False):
    for ax in axes:
        ax.xaxis.label.set_size(11)
        ax.yaxis.label.set_size(11)
        ax.legend(
            ncol=len(ax.get_legend_handles_labels()[1]),
            columnspacing=1.1 if compact else 2.0,
            frameon=False,
            fontsize=9.5,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.148 if not compact else -0.325),
            borderaxespad=0,
        )


def capacity(data):
    fig, axes = three_panels()
    for i, key in enumerate(["states", "alphabet"]):
        ax = axes[i]
        d = data[key]
        x = np.array(d["x"])
        series(ax, x, d["state"], r"Direct state readout ($A_{state}$)", BLUE, lw=2.2)
        series(ax, x, d["terminal"], r"Terminal output ($A_O$)", GREEN, "s--")
        ax.plot(
            x,
            100 / (x - 1) if not i else np.full(len(x), 100 / 31),
            ":",
            color=GREY,
            label="Chance baseline",
            lw=1.5,
        )
        ax.set(xticks=x, ylim=(-2, 105), xlim=(4, 68) if not i else (1, 17))
        ax.set_ylabel("Accuracy (%)", size=11)
        ax.set_xlabel(
            r"Number of states $|Q|$" if not i else r"Alphabet size $|\Sigma|$", size=11
        )
        ax.set_title(
            [
                r"(a) State Readout Accuracy vs. $|Q|$ ($|\Sigma|=8$)",
                r"(b) State Readout Accuracy vs. Alphabet Size ($|Q|=32$)",
            ][i],
            size=12,
            pad=9,
        )
    ax = axes[2]
    d = data["states"]
    for key, label, color, fmt in [
        ("same", r"Self-stability ($O_{same}$)", BLUE, "^-"),
        ("nearest", r"Nearest competitor ($O_{near}$)", RED, "v--"),
        ("margin", r"Separation margin ($M_{state}$)", ORANGE, "o-."),
    ]:
        series(ax, d["x"], d[key], label, color, fmt)
    ax.set(xticks=d["x"], xlim=(4, 68), ylim=(-0.05, 1.05))
    ax.set_xlabel(r"Number of states $|Q|$", size=11)
    ax.set_ylabel("Population Overlap / Margin", size=11)
    ax.set_title(
        r"(c) State Separation Margin vs. $|Q|$ ($|\Sigma|=8$)", size=12, pad=9
    )
    panel_legends(axes)
    return fig


def robustness(data):
    fig = page(411.59952, 325.19952)
    ax = panel(fig, 48.0125, 39.871875, 356.38702, 257.002645)
    for k, label, color, fmt in [
        ("random", "Random neuron substitution", BLUE, "o-"),
        ("mixture", "Confusable-symbol mixture", RED, "s--"),
        ("state_overlap", "Canonical-state overlap", GREEN, "^-."),
        ("frozen", "Frozen core (random substitution)", GREY, "D:"),
    ]:
        series(ax, data["x"], data[k], label, color, fmt, 2.2 if k == "random" else 2)
    ax.set(
        xticks=data["x"],
        xlim=(-0.02, 0.62),
        ylim=(-2, 105),
        xlabel=r"Corrupted input fraction $\rho$",
        ylabel="Accuracy / canonical-state overlap (%)",
    )
    ax.set_title("Robustness to Population-Code Corruption", pad=12)
    for spine in ax.spines.values():
        spine.set_visible(True)
    ax.legend(loc="lower left", labelspacing=0.3, framealpha=0.92, edgecolor=".8")
    return fig


def campus():
    from revision.campus_report import figure_data

    fig = page(440.39952, 624.759968)
    x, w, h = 90.54375, 335.702645, 187.144197
    labels = [
        r"$q_{\rm [" + v + "]}$"
        for v in (
            "K",
            r"K\cdot AE",
            r"K\cdot AE\cdot M",
            "camp",
            r"camp\cdot AH",
            "campus",
        )
    ] + ["Word 'camp'", "Word 'campus'"]
    matrices = figure_data()
    with plt.rc_context({"mathtext.fontset": "dejavusans"}):
        for key, letter, y in [("before", "a", 386.056397), ("after", "b", 97.786575)]:
            ax = panel(fig, x, y, w, h)
            vals = matrices[key]
            cmap = plt.get_cmap("YlGnBu")
            for (i, j), v in np.ndenumerate(vals):
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5), 1, 1, facecolor=cmap(v), edgecolor="none"
                    )
                )
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if v > 0.55 else "black",
                    weight="bold" if v > 0.55 else "normal",
                )
            ticks = [
                f"$t={i}$\n/{p}/"
                for i, p in enumerate(["K", "AE", "M", "P", "AH", "S"], 1)
            ]
            ax.set(xlim=(-0.5, 5.5), ylim=(7.5, -0.5), xticks=range(6), yticks=range(8))
            ax.set_xticklabels(ticks, size=9.2, weight="bold")
            ax.set_yticklabels(labels, size=9.2, weight="bold")
            for spine in ax.spines.values():
                spine.set_visible(True)
            ax.axvline(3.5, ls="--", lw=1.2, c="#dc2626")
            ax.axhline(5.5, ls="--", c="#475569", lw=1)
            for a, b, title, color in [
                (-0.42, 3.44, "Reused prefix", "#1e40af"),
                (3.56, 5.42, "Novel suffix", RED),
            ]:
                ax.plot([a, b], [-0.7, -0.7], clip_on=False, color=color, lw=1.6)
                ax.text(
                    (a + b) / 2,
                    -1.08,
                    title,
                    ha="center",
                    color=color,
                    size=9,
                    weight="bold",
                )
            ax.set_title(
                f"({letter}) {key.capitalize()} extension learning", pad=36, size=11
            )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(cmap=cmap),
        cax=panel(fig, x, 36.76, w, 10.32),
        orientation="horizontal",
    )
    # Matplotlib rasterises long colour scales by default, even in PDF files.
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.ax.tick_params(labelsize=9)
    bar.set_label("Mean State and Output population overlap", size=10)
    return fig


def branch_data():
    rows = json.loads((ROOT / "revision/branch_probe.json").read_text())
    groups = {}
    for beta in (0.003, 0):
        groups[beta] = []
        for m in range(0, 20, 2):
            subset = [r for r in rows if r["beta"] == beta and r["m"] == m]
            aligned = np.array([r["aligned"] for r in subset])

            def stats(v):
                return np.mean(v), np.std(v, ddof=1)

            groups[beta].append(
                {
                    "m": m,
                    "initial": stats([r["initial"] for r in subset]),
                    "prefix": stats(aligned[:, :m].mean(1)) if m else None,
                    "suffix": stats(aligned[:, m:].mean(1)),
                    "old": stats([np.mean(r["old"]) for r in subset]),
                    "retention": stats([r["retention"] for r in subset]),
                    "acquisition": stats([r["acquisition"] for r in subset]),
                }
            )
    return groups


def streams():
    with gzip.open(DATA / "runs.json.gz") as f:
        runs = json.load(f)["runs"]
    return [
        r
        for r in runs
        if r["configuration"].get("length") == 20
        and r["configuration"]["control"] in ("learned", "random")
    ]


def extension(*, compact=False):
    fig, axes = three_panels(compact=compact)
    a, b, c = axes
    x = np.arange(10) / 10
    plastic = branch_data()[0.003]
    for key, label, color, fmt in [
        ("retention", r"Base recognition ($A_{old}$)", BLUE, "o-"),
        ("acquisition", r"Extension acquisition ($A_{new}$)", GREEN, "s--"),
    ]:
        series(a, x, 100 * np.array([r[key] for r in plastic]), label, color, fmt, 2.2)
    if compact:
        a.lines[0].set_label("Base recognition")
        a.lines[1].set_label("Extension acquisition")
    a.axhline(100 / 9, color=GREY, ls=":", lw=1.5, label="Chance (11.1%)")
    a.set_title("(a) Behavioural Retention and Acquisition", size=12, pad=9)
    a.set(ylabel="Accuracy (%)", ylim=(-2, 108), xticks=x, xlim=(-0.04, 0.94))
    a.set_xlabel(r"Shared prefix ratio $r=m/L$")
    series(b, x[1:], [r["prefix"] for r in plastic[1:]], "Shared prefix", BLUE, lw=2.2)
    series(b, x, [r["suffix"] for r in plastic], "After branching", RED, "s--")
    series(b, x, [r["old"] for r in plastic], "Old trajectories", GREEN, "^-.")
    b.set_title("(b) Structural Reuse and Preservation", size=12, pad=9)
    b.set(ylabel="State overlap", ylim=(-0.06, 1.1), xticks=x, xlim=(-0.04, 0.94))
    b.set_xlabel(r"Shared prefix ratio $r=m/L$")
    scores = schedule_scores()
    for name, label, color, fmt in [
        ("baseline", "Original rate", RED, "o-"),
        ("core_1e-4", "Low fixed rate", BLUE, "s--"),
        ("core_1e-4_inverse", "Decreasing rate", GREEN, "^-."),
        ("frozen_random", "Frozen core", GREY, "x:"),
    ]:
        arr = 100 * scores[name]
        series(
            c, np.arange(11), np.c_[arr.mean(0), arr.std(0, ddof=1)], label, color, fmt
        )
    c.set_title("(c) Successive Learning Without Replay", size=12, pad=9)
    c.set(
        ylabel="All-label accuracy (%)",
        ylim=(0, 110),
        xticks=range(11),
        xlabel="Learning session (0 = base training)",
        xlim=(-0.4, 10.4),
    )
    if compact:
        c.lines[1].set_label("Low fixed")
        c.lines[2].set_label("Decreasing")
    panel_legends(axes, compact=compact)
    return fig


def schedule_scores():
    """Strict accuracy including the initial eight labels at session zero."""
    with gzip.open(ROOT / "revision/tuning_results/runs.json.gz") as f:
        runs = json.load(f)["runs"]
    scores = {}
    for row in runs:
        cfg = row["configuration"]
        if (
            cfg["stage"] != "confirmation"
            or cfg["length"] != 20
            or cfg["exposure"] != "stopped"
        ):
            continue
        pair = (cfg["seed"], cfg["stream_seed"])
        scores.setdefault(cfg["profile"]["name"], {})[pair] = [
            row["base"]["strict"]
        ] + [x["all"]["strict"] for x in row["sessions"]]
    return {name: np.array([v[k] for k in sorted(v)]) for name, v in scores.items()}


NAMES = (
    "Core_Model",
    "state_emergance",
    "Continual_Extension",
    "robustness",
    "phoneme_example",
)


def export(number, folder=Path("figures")):
    data = json.loads((ROOT / "artifacts/published_summary.json").read_text())
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (NAMES[number - 1] + ".pdf")
    if number == 1:
        path.write_bytes((ROOT / "artifacts/reference/core_model_O.pdf").read_bytes())
        return path
    with plt.rc_context(STYLE):
        fig = (
            lambda: capacity(data["capacity"]),
            extension,
            lambda: robustness(data["noise"]),
            campus,
        )[number - 2]()
        fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    return path


if __name__ == "__main__":
    for i in range(1, 6):
        print(export(i))
