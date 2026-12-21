"""Draw post-selection examples and budget comparisons from scored records."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK = "#122f43"
MUTED = "#52677a"
LINE = "#dde5e9"
NAMES = {"deterministic": "Deterministic", "combined": "Combined", "20b": "20B"}
COLORS = {"deterministic": "#205d9e", "combined": "#00816d", "20b": "#b44e19"}
EXAMPLES = (
    ("pool", "combined", "combined_pooled"),
    ("extra", "deterministic_time", "combined"),
)


def example(data: dict, first: str, second: str) -> tuple:
    """Display the largest mean difference, then the largest contributing draw.

    Choose the upper median schedule by signed difference in NMSE so that
    the figure does not show just the single most divergent event.
    """

    def difference(item):
        scores = item["scores"]
        return scores[first]["fresh"] - scores[second]["fresh"]

    key = max(
        data, key=lambda k: np.mean([difference(x) for x in data[k]["draws"].values()])
    )
    row = data[key]
    sample = max(row["draws"].values(), key=difference)
    scores = sample["scores"]
    delta = np.asarray(scores[first]["event_nmse"]) - scores[second]["event_nmse"]
    if not np.isfinite(delta).all() or not len(delta):
        raise ValueError("Expected finite paired schedule scores")
    schedule = int(np.argsort(delta, kind="stable")[len(delta) // 2])
    return key, row, sample, schedule


def _style(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=10, pad=6)
    ax.set_axisbelow(True)


def _mean(ax, methods, limit, title, caption):
    _style(ax)
    ax.text(0, 1.22, title, transform=ax.transAxes, color=INK, size=14, weight="bold")
    ax.text(0, 1.08, caption, transform=ax.transAxes, color=MUTED, size=10)
    ax.set_xlim(0, limit * 1.31)
    ax.set_ylim(-0.15, 3)
    ax.set_yticks([])
    ax.set_xticks([])
    for i, key in enumerate(NAMES):
        x = methods[key]["mean"]
        y = 2.18 - i
        ax.text(0, y + 0.36, NAMES[key], size=10.5, color=INK)
        ax.barh(y, x, height=0.33, color=COLORS[key])
        ax.text(
            x + limit * 0.022,
            y,
            f"{x:.5f}",
            ha="left",
            va="center",
            color=INK,
            size=11.5,
            weight="bold",
        )


def _trace(ax, row, sample, schedule):
    s = row["series"]
    t = s["time"]
    _style(ax)
    pad = 0.012 * (max(t) - min(t))
    ax.set_xlim(min(t) - pad, max(t) + pad)
    ax.grid(axis="y", color=LINE, lw=0.8)
    for name in ("deterministic", "combined"):
        curve = sample["scores"][name]["curve"]
        ax.plot(
            t,
            s["curves"][curve][schedule],
            color=COLORS[name],
            lw=2.2,
            ls="-" if name == "combined" else (0, (4, 2)),
            label=NAMES[name],
        )
    ax.plot(
        t,
        s["observed"][schedule],
        linestyle="none",
        marker="o",
        markerfacecolor="white",
        markeredgecolor=INK,
        markersize=4.5,
        label="Observed",
        markeredgewidth=1,
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("Time", color=MUTED, fontsize=10, labelpad=4)
    ax.set_ylabel("Output", color=MUTED, fontsize=10, labelpad=5)


def make(summary: dict, data: dict) -> bytes:
    """Return a print-resolution figure without modifying the experiment."""
    primary = summary["results"]["all"]["methods"]
    larger = summary["breadth"]["methods"]
    limit = max(scores[k]["mean"] for scores in (primary, larger) for k in NAMES)
    figure = Figure(figsize=(12, 8.45), facecolor="white")
    canvas = FigureCanvasAgg(figure)

    def line(x, y, s, **kw):
        figure.text(x, y, s, color=kw.pop("color", INK), **kw)

    line(
        0.055,
        0.948,
        "Forecasting new schedules for 72 hidden rate equations",
        size=21,
        weight="bold",
    )
    line(
        0.055,
        0.903,
        "Mean forecast NMSE across equations. Lower is better. "
        "Each 20B result averages three calls per equation.",
        size=11,
        color=MUTED,
    )
    _mean(
        figure.add_axes([0.055, 0.598, 0.421, 0.185]),
        primary,
        limit,
        "34,107 term sets per method",
        "Primary comparison   /   24 new schedules per equation",
    )
    _mean(
        figure.add_axes([0.553, 0.598, 0.421, 0.185]),
        larger,
        limit,
        "268,617 term sets per method",
        "Shared wider search   /   24 further schedules per equation",
    )
    line(
        0.055, 0.539, "Two examples from the primary comparison", size=15, weight="bold"
    )
    stories = {
        "pool": "Largest gain from pooling terms",
        "extra": "Largest gain over extra CPU search",
    }
    for i, (tag, a, b) in enumerate(EXAMPLES):
        story = stories[tag]
        key, row, sample, number = example(data, a, b)
        left = 0.095 + i * 0.495
        ax = figure.add_axes([left, 0.182, 0.372, 0.225])
        _trace(ax, row, sample, number)
        ident = int(key.split("-")[-1]) + 1
        line(left - 0.01, 0.475, f"#{ident}   {story}", size=12, weight="bold")
        line(
            left - 0.01,
            0.442,
            f"20B seed {sample['response']['seed']}   /   Schedule {number + 1} of 24",
            size=10,
            color=MUTED,
        )
    figure.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.065),
        frameon=False,
        ncols=3,
        fontsize=10,
        labelcolor=INK,
    )
    line(
        0.055,
        0.04,
        "Examples show the largest pooling gain and the largest combined gain "
        "over extra CPU search. Curves show the original two-block choices.",
        size=9,
        color=MUTED,
    )
    line(
        0.055,
        0.018,
        "Within each example we use the most influential draw and the middle "
        "schedule by signed NMSE difference. Both searches share training data.",
        size=9,
        color=MUTED,
    )
    target = BytesIO()
    canvas.print_figure(
        target, dpi=150, format="png", metadata={"Software": "Autoformalism"}
    )
    return target.getvalue()
