"""Single-column manuscript figures. Run from the repository root."""

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "revision/results"
BLUE, RED, TEAL, GREY = "#174c88", "#bb462c", "#087862", "#595562"
STYLE = {
    "font.size": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.55,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.labelpad": 1,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.fontsize": 6.4,
    "legend.frameon": False,
    "legend.handlelength": 2,
    "legend.columnspacing": 1.1,
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
}


def chart(n, height):
    fig, axes = plt.subplots(
        n, 1, figsize=(3.5, height), layout="constrained", squeeze=False
    )
    fig.get_layout_engine().set(h_pad=0.04, w_pad=0.04, hspace=0.03)
    return fig, axes[:, 0]


def series(ax, x, values, label, c, fmt="o-"):
    y, sd = np.array(values).T
    ax.plot(x, y, fmt, color=c, label=label, ms=3, lw=1.1)
    ax.fill_between(x, y - sd, y + sd, color=c, alpha=0.13, lw=0)
    ax.grid(axis="y", alpha=0.22, lw=0.5)


def architecture():
    fig, (ax,) = chart(1, 1.96)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, y, title, code in [
        (0.12, 0.61, "Input", r"$I_{\sigma_t}$"),
        (0.45, 0.61, "Transition", r"$A_t$"),
        (0.81, 0.61, "State", r"$S_t$"),
        (0.63, 0.20, "Output", r"$O_T$"),
    ]:
        ax.text(
            x,
            y,
            title + "\n" + code,
            ha="center",
            va="center",
            fontsize=8.5,
            bbox={
                "boxstyle": "round,pad=.42",
                "fc": "white",
                "ec": TEAL if title == "Output" else BLUE,
            },
        )

    def arrow(start, end, bend=0, color=BLUE):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                connectionstyle=f"arc3,rad={bend}",
                arrowstyle="-|>",
                color=color,
                mutation_scale=9,
                lw=1.2,
                shrinkA=0,
                shrinkB=0,
            )
        )

    arrow((0.19, 0.61), (0.342, 0.61))
    arrow((0.557, 0.61), (0.74, 0.61))
    arrow((0.77, 0.74), (0.48, 0.74), 0.44)
    arrow((0.864, 0.725), (0.88, 0.61), -3.6)
    ax.text(0.62, 0.94, r"Previous State $S_{t-1}$", ha="center")
    arrow((0.46, 0.48), (0.565, 0.32), color=TEAL)
    arrow((0.8, 0.48), (0.695, 0.32), color=TEAL)
    ax.text(0.12, 0.42, "Fixed code", ha="center")
    ax.text(0.44, 0.17, "Terminal readout only", ha="right", color=TEAL)
    return fig


def capacity(data):
    fig, axes = chart(3, 5.45)
    for i, key in enumerate(["states", "alphabet"]):
        ax = axes[i]
        d = data[key]
        x = np.array(d["x"])
        series(ax, x, d["state"], r"State $A_{\mathrm{state}}$", BLUE)
        series(ax, x, d["terminal"], r"Output $A_O$", TEAL, "s--")
        ax.plot(
            x,
            100 / (x - 1) if not i else np.full(len(x), 100 / 31),
            ":",
            color=GREY,
            label="Chance",
        )
        ax.set(
            xticks=x,
            ylim=(-2, 107),
            yticks=[0, 25, 50, 75, 100],
            ylabel="Accuracy (%)",
            xlabel=r"States $|Q|$" if not i else r"Alphabet size $|\Sigma|$",
        )
        ax.set_title(
            [r"(a) State count at $|\Sigma|=8$", r"(b) Alphabet size at $|Q|=32$"][i],
            loc="left",
        )
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.52, 0.13))
    ax = axes[2]
    d = data["states"]
    for key, label, c, fmt in [
        ("same", "Same state", BLUE, "o-"),
        ("nearest", "Nearest rival", RED, "s--"),
        ("margin", "Margin", TEAL, "^-."),
    ]:
        series(ax, d["x"], d[key], label, c, fmt)
    ax.set(
        xticks=d["x"],
        xlabel=r"States $|Q|$",
        ylabel="Overlap or margin",
        ylim=(-0.06, 1.09),
    )
    ax.set_title(r"(c) State separation at $|\Sigma|=8$", loc="left")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.29))
    return fig


def robustness(data):
    fig, (ax,) = chart(1, 2.6)
    for k, label, c, fmt in [
        ("random", "Random replacement", BLUE, "o-"),
        ("mixture", "Symbol mixture", RED, "s--"),
        ("frozen", "Frozen, random replacement", GREY, "D-."),
        ("state_overlap", "State overlap", TEAL, "^:"),
    ]:
        series(ax, data["x"], data[k], label, c, fmt)
    ax.set(
        xticks=data["x"],
        xlabel=r"Corrupted fraction $\rho$",
        ylabel="Accuracy or overlap (%)",
        ylim=(0, 106),
    )
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.46, 1))
    return fig


def campus():
    fig, axes = chart(2, 4.65)
    with np.load(DATA / "campus_populations.npz") as z:
        for ax, key, letter in zip(axes, ["before", "after"], "ab"):
            values = z[key]
            ax.imshow(values, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
            for (i, j), v in np.ndenumerate(values):
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if v > 0.55 else "black",
                )
            ax.set(
                xticks=range(6),
                xticklabels=["K", "AE", "M", "P", "AH", "S"],
                yticks=range(8),
                yticklabels=[
                    "K",
                    "K AE",
                    "K AE M",
                    "K AE M P",
                    "K AE M P AH",
                    "K AE M P AH S",
                    "Output camp",
                    "Output campus",
                ],
            )
            ax.axvline(3.5, ls="--", lw=0.9, c=RED)
            ax.axhline(5.5, c=GREY, lw=1)
            ax.set_title(f"({letter}) {key.capitalize()} learning campus", loc="left")
    axes[-1].set_xlabel("Presented phoneme")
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


def extension():
    fig, (a, b, c) = chart(3, 5.25)
    groups = branch_data()
    x = np.arange(10) / 10
    plastic = groups[0.003]
    for key, label, color, fmt in [
        ("retention", "Eight base sequences", BLUE, "o-"),
        ("acquisition", "New sequence", TEAL, "s--"),
    ]:
        series(a, x, 100 * np.array([r[key] for r in plastic]), label, color, fmt)
    a.set_title(
        f"(a) Single addition (initial base accuracy {plastic[0]['initial'][0]:.0%})",
        loc="left",
    )
    a.set(ylabel="Accuracy (%)", ylim=(-4, 108), xticks=x)
    a.legend(loc="lower center", ncol=2)
    series(b, x[1:], [r["prefix"] for r in plastic[1:]], "Shared prefix", BLUE)
    series(b, x, [r["suffix"] for r in plastic], "After split", RED, "s--")
    series(b, x, [r["old"] for r in plastic], "Old paths", TEAL, "^-.")
    b.set_title("(b) State overlap across training", loc="left")
    b.set(
        ylabel="Overlap",
        ylim=(-0.06, 1.08),
        xticks=x,
        xlabel=r"Shared fraction $m/L$ in (a) and (b)",
    )
    b.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    scores = schedule_scores()
    for name, label, color, fmt in [
        ("baseline", "Original rate", RED, "o-"),
        ("core_1e-4", "Low fixed rate", BLUE, "s--"),
        ("core_1e-4_inverse", "Decreasing rate", TEAL, "^-."),
        ("frozen_random", "Frozen core", GREY, "x:"),
    ]:
        arr = 100 * scores[name]
        series(
            c, np.arange(11), np.c_[arr.mean(0), arr.std(0, ddof=1)], label, color, fmt
        )
    c.set_title("(c) Successive additions without replay", loc="left")
    c.set(
        ylabel="All seen, correct (%)",
        ylim=(0, 110),
        xticks=range(11),
        xlabel="Session (0 = base training)",
    )
    c.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.27))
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
    with plt.rc_context(STYLE):
        fig = (
            architecture,
            lambda: capacity(data["capacity"]),
            extension,
            lambda: robustness(data["noise"]),
            campus,
        )[number - 1]()
        fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
    return path


if __name__ == "__main__":
    for i in range(1, 6):
        print(export(i))
