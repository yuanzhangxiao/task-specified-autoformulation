"""Display a locked paired comparison. Event labels affect only the figure."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.graph_release import release

from . import panel

INK = "#172f41"
STYLE = {
    "broad": ("#756a9b", "Original sequential fit", (0, (2, 1.5))),
    "clean": ("#007970", "Joint fit · subset terms", "-"),
    "hindsight": ("#c5521e", "Joint fit · hindsight terms", (0, (5, 2))),
}


def draw(root: Path, public: Path, examples: list[str]):
    """Give disqualified endpoints separate markings wherever displayed."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    rows = release.packet(public)[1]
    issued = sealed_read(root / "forecasts.json")
    report = sealed_read(root / "scores.json")
    if issued["source"] != panel.identity() or panel.score(issued, rows) != {
        k: v for k, v in report.items() if k != "artifact_sha256"
    }:
        raise ValueError("Figure does not match saved scores")
    obs = {r["trajectory_id"]: r for r in rows}
    fig = plt.figure(figsize=(12.8, 8.2), facecolor="white")
    layout = fig.add_gridspec(
        2,
        2,
        left=0.07,
        right=0.97,
        top=0.795,
        bottom=0.145,
        hspace=0.46,
        wspace=0.16,
        height_ratios=(1.06, 0.92),
    )
    fig.text(
        0.045,
        0.934,
        "How much does the set of equation terms matter?",
        fontsize=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.889,
        "Each pair of joint fits starts from the same 15-event parent. "
        "The hindsight terms were chosen using all 16 events.",
        fontsize=11.5,
        color=INK,
    )
    handles = [Line2D([], [], lw=2, color=INK, label="Observed")]
    for color, label, ls in STYLE.values():
        handles.append(Line2D([], [], lw=2.2, ls=ls, label=label, color=color))
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.864),
        fontsize=10.5,
    )
    top = fig.add_subplot(layout[0, :])
    keys = sorted(obs)
    for i, key in enumerate(keys):
        if key in examples:
            top.axvspan(i - 0.47, i + 0.47, color="#f1f1e7", zorder=0)
        for j, arm in enumerate(STYLE):
            value = report["cases"][key][arm]
            display = value.get("illustration_only", value)
            if "nmse" not in display:
                continue
            symbol = "o" if panel.qualified(value) else "x"
            top.scatter(
                i + 0.2 * (j - 1),
                display["nmse"],
                s=45,
                marker=symbol,
                color=STYLE[arm][0],
                zorder=4,
            )
    top.set_xticks(range(len(keys)), [k.removeprefix("train_") for k in keys])
    top.set_xlim(-0.58, len(keys) - 0.42)
    top.set_yscale("log")
    top.set_ylabel("Omitted NMSE · log scale")
    top.set_xlabel("Omitted training event")
    axes = [fig.add_subplot(layout[1, j]) for j in range(2)]
    differences = []
    for ax, key in zip(axes, examples, strict=True):
        t = obs[key]["time"]
        ax.plot(t, next(iter(obs[key]["targets"].values())), lw=2.5, color=INK)
        failed = []
        for arm, (color, _, ls) in STYLE.items():
            value = issued["records"][key]["arms"][arm]["curve"]
            curve = value.get("illustration_only", value)
            if not panel.qualified(value):
                failed.append(arm)
            if "predicted" in curve:
                ax.plot(t, curve["predicted"], color=color, lw=1.9, ls=ls)
        subtitle = "   /   " + ", ".join(failed) + " excluded" if failed else ""
        ax.set_title(key + subtitle, loc="left", color=INK, weight="bold", size=11)
        ax.set_xlim(t[0], t[-1])
        ax.set_xlabel("Time")
        arms = issued["records"][key]["arms"]
        b, c = (arms[a]["curve"].get("predicted") for a in ("broad", "clean"))
        if b and c:
            differences.append(max(abs(i - j) for i, j in zip(b, c, strict=True)))
    axes[0].set_ylabel("Measured output")
    for ax in [top, *axes]:
        ax.grid(axis="y", color="#dce2e7", lw=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#c0c9d1")
        ax.tick_params(colors=INK, length=2.5)
    if len(differences) == len(examples):
        fig.text(
            0.045,
            0.055,
            "Across the two overlays, the largest gap between the sequential "
            f"and subset joint fits is {max(differences):.3g} output units.",
            fontsize=9.5,
            color=INK,
        )
    fig.text(
        0.045,
        0.029,
        "Crosses show excluded numerical diagnostics. Circles show qualified fits. "
        "NMSE excludes the initial value and uses variance across 15 training events.",
        fontsize=9.5,
        color=INK,
    )
    for ext in ("png", "pdf"):
        opts = {"metadata": {"CreationDate": None}} if ext == "pdf" else {}
        fig.savefig(root.parent / ("comparison." + ext), dpi=180, **opts)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--examples", nargs=2, required=True)
    a = parser.parse_args()
    draw(a.root, a.public, a.examples)
