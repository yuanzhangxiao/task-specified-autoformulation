"""Draw the two coverage groups and decompose the paired differences."""

from __future__ import annotations

from io import BytesIO

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from . import family_space, menus, overview

LABELS = ("Smaller", "Wider")


def contribution(row: dict) -> list[float]:
    """Partition the signed net change without double-counting the largest case."""
    gap = row["gap"]["20b"]
    if gap["largest_id"] != 24 or gap["sum"] <= 0:
        raise ValueError("This graphic describes the archived comparison")
    missed = gap["largest_contribution"]
    present, offered = (gap["by_group"][k] for k in ("catalogue", "offered"))
    return [
        v / gap["sum"]
        for v in (missed, offered, present - offered - missed, gap["sum"] - present)
    ]


def make(info: dict) -> bytes:
    """Use a zero baseline in both panels. Print the value of every bar."""
    tables = [info["tables"][key]["original"] for key in family_space.BUDGETS]
    law = next(r for r in info["laws"] if r["id"] == 24)
    if not law["catalogue"] or any(law[k]["offered"] for k in family_space.BUDGETS):
        raise ValueError("Cannot decompose the expected groups")
    fig = Figure(figsize=(12.5, 7.4), dpi=160, facecolor="white")
    FigureCanvasAgg(fig)
    ink, muted = overview.INK, overview.MUTED
    fig.text(
        0.04,
        0.93,
        "Could the deterministic library express the true equation?",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.04,
        0.878,
        "Mean forecast NMSE on 72 equations   /   Lower is better   /   "
        "Each panel has its own scale",
        fontsize=11,
        color=muted,
    )
    for j, (group, label) in enumerate(
        (("inside", "In the full library"), ("outside", "Outside the full library"))
    ):
        ax = fig.add_axes([0.044 + 0.497 * j, 0.485, 0.405, 0.25])
        ax.set_axis_off()
        data = [d["catalogue"][group] for d in tables]
        ax.text(
            0,
            1.14,
            f"{label}   ·   {data[0]['n']}",
            transform=ax.transAxes,
            fontsize=14,
            weight="bold",
            color=ink,
        )
        limit = max(row["methods"][k]["mean"] for row in data for k in menus.METHODS)
        ax.set_xlim(0, 1.44 * limit)
        ax.set_ylim(-0.4, 6.2)
        for i, k in enumerate(menus.METHODS):
            if j == 0:
                fig.text(
                    0.043 + i * 0.152,
                    0.421,
                    "■   " + overview.NAMES[k],
                    color=overview.COLORS[k],
                    weight="bold",
                    fontsize=11,
                )
            for b, block in enumerate(data):
                y = 5.65 - i * 0.89 - 3.65 * b
                val = block["methods"][k]["mean"]
                ax.barh(y, val, height=0.6, color=overview.COLORS[k])
                ax.text(
                    val + 0.025 * limit,
                    y,
                    f"{val:.6f}",
                    ha="left",
                    va="center",
                    color=ink,
                    size=10.5,
                )
                if not i:
                    ax.text(
                        limit * 1.47,
                        y - 0.89,
                        LABELS[b],
                        color=muted,
                        size=11,
                        ha="right",
                        va="center",
                    )
    fig.text(
        0.04,
        0.325,
        "Where did the mean advantage over 20B come from?",
        weight="bold",
        fontsize=14,
        color=ink,
    )
    fig.text(
        0.04,
        0.28,
        "Share of the net NMSE difference from each group. Both searches missed "
        "the exact form of equation 24.",
        size=10.5,
        color=muted,
    )
    ax = fig.add_axes([0.12, 0.122, 0.832, 0.125])
    ax.set_axis_off()
    colors = ["#304d70", "#218575", "#88b1ad", "#dfb167"]
    captions = [
        "Equation 24 alone",
        "Exact form reached the fitter",
        "Other covered equations",
        "Outside the library",
    ]
    for y, row in zip((1, 0), tables, strict=True):
        x = 0
        ax.text(-0.013, y, LABELS[1 - y], ha="right", va="center", size=11, color=muted)
        for i, v in enumerate(contribution(row)):
            if v < 0:
                raise ValueError("Signed shares need a different chart")
            ax.barh(y, v, left=x, color=colors[i], height=0.72)
            if v > 0.045:
                ax.text(
                    x + v / 2,
                    y,
                    f"{v:.1%}",
                    ha="center",
                    va="center",
                    color="white" if i < 2 else ink,
                    size=10.5,
                    weight="bold",
                )
            x += v
    ax.set_xlim(0, 1)
    fig.legend(
        handles=[
            Patch(color=c, label=s) for c, s in zip(colors, captions, strict=True)
        ],
        loc="lower left",
        bbox_to_anchor=(0.032, 0.033),
        frameon=False,
        ncol=4,
        fontsize=10.5,
        labelcolor=ink,
    )
    stream = BytesIO()
    fig.savefig(stream, format="png")
    return stream.getvalue()
