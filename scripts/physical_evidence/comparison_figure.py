"""The main visual distinction between tracking a signal and explaining it alone."""

from __future__ import annotations

import io

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from .figure import GRID, INK, MUTED, ORANGE, PAPER, TEAL, _decorate

COLS = (
    ("target", "Proposed state", INK, "o"),
    ("old_rival", "Closest original rival", "#7c73a4", "^"),
    ("quadratic", "Current signals with products", ORANGE, "s"),
    ("history", "Current signals with one lag", TEAL, "D"),
)


def _panel(ax, rows: list[dict], key: str, title: str):
    _decorate(ax, title)
    threshold = rows[0]["checks"][key]["tolerance"]
    ax.set_xscale("log")
    ax.axvspan(0.00065, threshold, color=TEAL, alpha=0.052)
    ax.axvline(threshold, color=MUTED, lw=1.1, ls=":")
    for index, row in enumerate(rows):
        comparison = row["checks"][key]
        if not np.isclose(comparison["tolerance"], threshold, rtol=1e-12, atol=0):
            raise ValueError("Cannot display different tolerances on a shared axis")
        for i, (name, _, color, marker) in enumerate(COLS):
            v = (
                comparison[name]
                if name in comparison
                else comparison["rivals"][name]["rms"]
            )
            ax.scatter(
                max(0.001, v),
                index + (i - 1.5) * 0.175,
                marker=marker,
                s=65 if name == "target" else 41,
                color=color,
                lw=0,
                zorder=3,
            )
        ax.axhline(index + 0.5, lw=0.75, color=GRID)
        status = comparison["status"]
        tag, color = {
            "within_and_separated": ("Distinct", TEAL),
            "misses_tolerance": ("Miss", ORANGE),
            "another_explanation_fits": ("Shared", MUTED),
            "withheld": ("Open", MUTED),
        }[status]
        ax.text(
            2.6,
            index,
            tag,
            ha="left",
            va="center",
            color=color,
            fontsize=10,
            fontweight="medium",
        )
    ax.set_yticks(range(len(rows)), [item["sensor"] for item in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(0.00065, 8.5)
    ax.set_xticks([0.001, 0.01, 0.1, 1], labels=["≤0.001", "0.01", "0.10", "1"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("RMS error in pilot SDs, logarithmic scale", labelpad=6, color=MUTED)


def render(rows: list[dict]) -> bytes:
    """One row per prelinked physical role, in release order."""
    with rc_context({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK}):
        fig = Figure(figsize=(13.5, 7.35), dpi=150, facecolor=PAPER)
        canvas = FigureCanvasAgg(fig)
        fig.text(
            0.046,
            0.925,
            "A closer rival changes what the measurement establishes",
            fontsize=21,
            fontweight="semibold",
        )
        fig.text(
            0.046,
            0.866,
            "A distinct match puts the proposed state left of the 0.10 line "
            "and all rivals to its right.",
            fontsize=13,
            color=MUTED,
        )
        icons = [
            Line2D([], [], color=c, marker=m, linestyle="none", ms=7.5, label=label)
            for _, label, c, m in COLS
        ]
        fig.legend(
            handles=icons,
            loc="upper left",
            bbox_to_anchor=(0.037, 0.828),
            ncol=len(icons),
            frameon=False,
            handletextpad=0.4,
            columnspacing=1.2,
        )
        _panel(
            fig.add_axes((0.115, 0.209, 0.354, 0.48)),
            rows,
            "panel",
            "Two selected times per event",
        )
        _panel(
            fig.add_axes((0.60, 0.209, 0.354, 0.48)),
            rows,
            "grid",
            "All 601 times per event",
        )
        fig.text(
            0.046,
            0.07,
            "Shared means at least one rival also fits. Miss means the proposed state "
            "exceeds tolerance. Each space gets a common fit over 12 events.",
            fontsize=10,
            color=MUTED,
        )
        fig.text(
            0.046,
            0.028,
            "The original rivals include a joint linear proxy. Both new proxies use "
            "only public signals. No causal attribution follows from this test.",
            fontsize=10,
            color=MUTED,
        )
        buffer = io.BytesIO()
        canvas.print_png(buffer)
        return buffer.getvalue()
