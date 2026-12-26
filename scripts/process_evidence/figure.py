"""Make a compact, explicitly retrospective comparison for two scalar examples."""

from __future__ import annotations

import io
import re

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .selection import PRIMARY

INK, TEAL, CLAY, NOTE = "#173843", "#00766b", "#bb5921", "#516773"
CONTROL = "control/primary"


def biggest(systems: list[dict]) -> list[dict]:
    """Select examples for display only, reporting all their validation curves."""
    scalar = [s for s in systems if len(s["targets"]) == 1]
    return sorted(
        scalar,
        key=lambda s: (
            s["table"][PRIMARY]["validation"] - s["table"][CONTROL]["validation"],
            s["system"],
        ),
    )[:2]


def short(name: str) -> str:
    raw = name.removeprefix("validation_").replace("_", " ")
    fixed = re.sub(r"(\d+)p(\d+)", r"\1.\2", raw)
    return re.sub(
        r"\b(p|r|nu)(\d)",
        lambda m: {"p": "period ", "r": "rate ", "nu": "frequency "}[m[1]] + m[2],
        fixed,
    ).capitalize()


def draw(data: dict) -> bytes:
    rows = biggest(data["systems"])
    if len(rows) != 2 or any(len(s["validation"]) != 4 for s in rows):
        raise ValueError("Expected two scalar examples and four issued events each")
    f = Figure(figsize=(14.4, 8.9), dpi=120, facecolor="#ffffff")
    canvas = FigureCanvasAgg(f)
    f.text(
        0.046,
        0.945,
        "The two largest validation gains",
        size=22,
        weight="bold",
        color=INK,
    )
    f.text(
        0.047,
        0.902,
        "Every validation event for the two scalar systems with the largest "
        "mean NMSE reductions. Each label gives refit → revision.",
        size=11,
        color=NOTE,
    )
    styles = [
        {
            "color": INK,
            "marker": "o",
            "markersize": 3,
            "linewidth": 0.8,
            "label": "Observed",
        },
        {"color": CLAY, "ls": "--", "linewidth": 1.8, "label": "Refitted"},
        {"color": TEAL, "linewidth": 2.1, "label": "Revised"},
    ]
    f.legend(
        [Line2D([], [], **v) for v in styles],
        [v["label"] for v in styles],
        ncol=3,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.969, 0.994),
        fontsize=11,
        labelcolor=INK,
        columnspacing=1.4,
    )
    for i, s in enumerate(rows):
        name = s["targets"][0]
        early, new = (s["table"][t] for t in (CONTROL, PRIMARY))
        tag = s["system"]
        y = 0.842 - 0.394 * i
        f.text(
            0.048,
            y,
            f"{tag}   /   {name.replace('_', ' ')}",
            size=14,
            weight="bold",
            color=INK,
        )
        a, b = early["validation"], new["validation"]
        f.text(
            0.968,
            y,
            f"Mean NMSE   {a:.5g}  →  {b:.5g}",
            size=13,
            color=TEAL,
            ha="right",
            weight="bold",
        )
        f.add_artist(
            Line2D(
                [0.048, 0.968],
                [y - 0.015, y - 0.015],
                transform=f.transFigure,
                color="#c8d6d8",
                linewidth=1.1,
            )
        )
        losses = {(r["policy"], r["event"]): r["validation_nmse"] for r in s["events"]}
        for j, v in enumerate(s["validation"]):
            ax = f.add_axes([0.065 + 0.237 * j, y - 0.325, 0.193, 0.211])
            time = v["clock"]
            truth = v["measurements"][name]
            for k, c in [(1, early), (2, new)]:
                ax.plot(time, v["models"][c["key"]][name], **styles[k])
            ax.plot(
                time,
                truth,
                **styles[0],
                markevery=max(1, len(time) // 28),
                mec="white",
                mew=0.32,
            )
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce4e5", lw=0.7)
            ax.margins(x=0.016, y=0.08)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.tick_params(axis="both", length=0, labelsize=8.7, colors=NOTE, pad=4)
            ax.spines[:].set_visible(False)
            a, b = (losses[t, v["name"]] for t in (CONTROL, PRIMARY))
            ax.text(
                0,
                1.235,
                short(v["name"]),
                color=INK,
                fontsize=11,
                transform=ax.transAxes,
                weight="bold",
                clip_on=False,
                parse_math=False,
            )
            ax.text(
                0,
                1.075,
                f"{a:.4g}  →  {b:.4g}",
                transform=ax.transAxes,
                color=CLAY if b > a else TEAL,
                fontsize=10.5,
                weight="medium",
            )
    f.text(
        0.048,
        0.054,
        "Horizontal axis   Elapsed time in task units      /      Vertical axis   "
        "Measured quantity with independent scales for each event",
        size=10,
        color=NOTE,
    )
    f.text(
        0.048,
        0.023,
        "Each curve starts from the allowed initial measurement and receives no "
        "further updates. The report includes all nine systems.",
        size=10,
        color=NOTE,
    )
    out = io.BytesIO()
    canvas.print_png(out, metadata={"Software": "Autoformalism"})
    return out.getvalue()
