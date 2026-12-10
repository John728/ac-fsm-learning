"""Figure rendering from explicitly supplied data; no simulation or cache lookup."""

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#243b8a"
GREEN = "#12813b"
RED = "#c72730"
ORANGE = "#d97800"


def style():
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
        }
    )


def band(ax, x, values, label, color, linestyle="-", marker="o"):
    mean, std = np.asarray(values).T
    ax.plot(
        x,
        mean,
        label=label,
        color=color,
        linestyle=linestyle,
        marker=marker,
        markersize=4,
    )
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13)
    ax.grid(alpha=0.18)


def architecture():
    fig, ax = plt.subplots(figsize=(9, 3))
    positions = {
        "Input I": (0.08, 0.5),
        "Transition A": (0.4, 0.5),
        "State S": (0.75, 0.5),
        "Output O": (0.6, 0.08),
    }
    for label, xy in positions.items():
        ax.text(
            *xy,
            label,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=.5", "fc": "white", "ec": BLUE},
        )
    for source, target, rad in [
        ("Input I", "Transition A", 0),
        ("Transition A", "State S", 0),
        ("State S", "Transition A", 0.45),
        ("Transition A", "Output O", 0),
        ("State S", "Output O", 0),
    ]:
        ax.annotate(
            "",
            xy=positions[target],
            xytext=positions[source],
            arrowprops={
                "arrowstyle": "->",
                "connectionstyle": f"arc3,rad={rad}",
                "shrinkA": 35,
                "shrinkB": 35,
            },
        )
    ax.annotate(
        "",
        xy=(0.79, 0.57),
        xytext=(0.71, 0.57),
        arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=-2.5"},
    )
    ax.set(xlim=(0, 0.95), ylim=(-0.12, 1))
    ax.axis("off")
    return fig


def capacity(data):
    fig, axes = plt.subplots(3, 1, figsize=(7, 11), layout="constrained")
    for ax, key, title in zip(
        axes[:2],
        ["states", "alphabet"],
        ["(a) State count; alphabet = 8", "(b) Alphabet size; Q = 32"],
    ):
        d = data[key]
        x = d["x"]
        band(ax, x, d["state"], "State readout", BLUE)
        band(ax, x, d["terminal"], "Terminal output", GREEN, "--", "s")
        chance = (
            100 / (np.asarray(x) - 1)
            if key == "states"
            else np.repeat(100 / 31, len(x))
        )
        ax.plot(x, chance, ":", color=BLUE, label="Uniform chance (non-root states)")
        ax.set(
            title=title,
            ylabel="Accuracy (%)",
            ylim=(0, 105),
            xticks=x,
            xlabel="States Q (including root)" if key == "states" else "Alphabet size",
        )
        ax.legend(loc="lower right", fontsize=8)
    d = data["states"]
    ax = axes[2]
    for key, label, color, line in [
        ("same", "Self-stability", BLUE, "-"),
        ("nearest", "Nearest competitor", RED, "--"),
        ("margin", "Separation margin", ORANGE, "-."),
    ]:
        band(ax, d["x"], d[key], label, color, line)
    ax.set(
        title="(c) State stability and separation; alphabet = 8",
        xlabel="States Q (including root)",
        ylabel="Population overlap / margin",
        xticks=d["x"],
        ylim=(-0.03, 1.05),
    )
    ax.legend(fontsize=8)
    return fig


def continual(data):
    fig, axes = plt.subplots(2, 1, figsize=(7, 8), layout="constrained")
    x = data["x"]
    band(axes[0], x, data["retention"], "Base retention", BLUE)
    band(axes[0], x, data["acquisition"], "Extension acquisition", GREEN, "--", "s")
    axes[0].axhline(100 / 9, color=RED, ls=":", label="Chance: 1/9")
    axes[0].set(
        title="(a) Behavioural retention and acquisition",
        ylabel="Accuracy (%)",
        ylim=(0, 105),
    )
    band(axes[1], x, data["reuse"], "Trajectory reuse", BLUE)
    axes[1].plot(x, x, "--", color="gray", label="Proportional reuse")
    axes[1].set(
        title="(b) Internal trajectory reuse",
        xlabel="Shared-prefix ratio",
        ylabel="Mean neuronal overlap",
        ylim=(0, 1.05),
    )
    for ax in axes:
        ax.legend(fontsize=9)
    return fig


def robustness(data):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for key, label, color, line in [
        ("random", "Random-neuron substitution", BLUE, "-"),
        ("mixture", "Competing-symbol mixture", RED, "--"),
        ("state_overlap", "Canonical-state overlap", GREEN, "-."),
    ]:
        band(ax, data["x"], data[key], label, color, line)
    ax.set(
        xlabel="Corrupted input fraction",
        ylabel="Accuracy / state overlap (%)",
        ylim=(0, 105),
        title="Robustness to population-code corruption",
    )
    ax.legend(fontsize=9)
    return fig


def campus(data):
    fig, axes = plt.subplots(2, 1, figsize=(7, 9), layout="constrained")
    for ax, key, title in zip(
        axes, ["before", "after"], ["(a) Before extension", "(b) After extension"]
    ):
        values = np.asarray(data[key])
        im = ax.imshow(values, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        for (i, j), value in np.ndenumerate(values):
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.6 else "black",
                fontsize=9,
            )
        ax.set(
            title=title,
            xticks=range(6),
            xticklabels=["/K/", "/AE/", "/M/", "/P/", "/AH/", "/S/"],
            yticks=range(8),
            yticklabels=[
                "q[K]",
                "q[K AE]",
                "q[K AE M]",
                "q[camp]",
                "q[camp AH]",
                "q[campus]",
                "Word camp",
                "Word campus",
            ],
        )
        ax.axvline(3.5, color=RED, ls="--")
        ax.axhline(5.5, color="gray", ls="--")
    fig.colorbar(
        im, ax=axes, label="Displayed overlap (rounded published values)", shrink=0.65
    )
    return fig


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}")


def fresh_continual(rows, gated):
    selected = [r for r in rows if r["gated"] == gated]
    xs = sorted({r["ratio"] for r in selected})
    data = {"x": xs}
    for key in ("retention", "acquisition", "reuse"):
        data[key] = []
        for x in xs:
            values = np.array([r[key] for r in selected if r["ratio"] == x])
            scale = 1 if key == "reuse" else 100
            data[key].append(
                [
                    float(values.mean() * scale),
                    float(values.std(ddof=1) * scale) if len(values) > 1 else 0.0,
                ]
            )
    fig = continual(data)
    fig.suptitle(
        f"Fresh reconstruction: {'prefix-gated' if gated else 'fully plastic'}"
    )
    return fig


def fresh_robustness(pairs):
    xs = sorted({r["rho"] for pair in pairs for r in pair["learned"]["noise"]})
    data = {"x": xs}
    for key, mode, field in [
        ("random", "random", "accuracy"),
        ("mixture", "mixture", "accuracy"),
        ("state_overlap", "random", "state_overlap"),
    ]:
        data[key] = []
        for x in xs:
            values = np.array(
                [
                    r[field] * 100
                    for pair in pairs
                    for r in pair["learned"]["noise"]
                    if r["mode"] == mode and r["rho"] == x
                ]
            )
            data[key].append(
                [
                    float(values.mean()),
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                ]
            )
    fig = robustness(data)
    fig.suptitle("Fresh reconstruction (single-seed bands are zero)")
    return fig
