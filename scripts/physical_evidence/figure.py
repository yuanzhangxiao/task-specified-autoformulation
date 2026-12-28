"""Static scientific figure of the two comparison sets and their repeat counts."""

from __future__ import annotations

import io
import math

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

INK, MUTED = "#172e3a", "#415d6c"
TEAL, ORANGE = "#00796b", "#b34710"
GRID, PAPER = "#d7e0e3", "#ffffff"


def _decorate(ax, name: str):
    ax.set_title(name, loc="left", fontsize=13, fontweight="semibold", pad=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelcolor=MUTED, labelsize=10)
    ax.set_axisbelow(True)


def _distance(ax, rows: list[dict], tau: float):
    _decorate(ax, "A     Sensor error on two sets of time points")
    ax.axvspan(0, tau, color=TEAL, alpha=0.07)
    ax.axvline(tau, color=TEAL, ls=":", lw=1.3)
    upper = 0
    for i, row in enumerate(rows):
        d, g = [
            row["panels"][k]["refined"]["normalized_rms"]["proposed"]
            for k in ("2", "grid")
        ]
        upper = max(upper, d, g)
        ax.plot([d, g], [i - 0.125, i + 0.125], color=GRID, zorder=1, lw=1.6)
        ax.scatter(d, i - 0.125, marker="o", s=52, color=TEAL, zorder=2)
        ax.scatter(g, i + 0.125, marker="D", s=34, color=INK, zorder=2)
        ax.annotate(
            "<0.001" if g < 0.001 else f"{g:.3f}",
            (g, i + 0.125),
            xytext=(8, -3),
            textcoords="offset points",
            fontsize=9.5,
        )
    ax.set_xlim(-0.024 * upper, max(upper * 1.28, tau * 2))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.set_yticks(range(len(rows)), [r["sensor"] for r in rows])
    ax.grid(axis="y", color=GRID, lw=0.75)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(
        "RMS error in pilot SDs    ·    dotted line at 0.10", color=MUTED, labelpad=8
    )


def _counts(ax, rows: list[dict]):
    _decorate(ax, "B     Repeats per selected position for 90% power")
    ax.set_xscale("log", base=2)
    ax.set_xticks(
        [1, 2, 4, 8, 16, 32, 64], labels=["1", "2", "4", "8", "16", "32", "64"]
    )
    ax.set_xlim(0.94, 106)
    for i, row in enumerate(rows):
        lo, hi = row["costs"]["extra"]
        minimum = row["costs"]["min"]
        if not minimum:
            ax.text(
                1.1,
                i,
                "Outside tolerance even with clean data",
                color=ORANGE,
                fontsize=10,
                va="center",
            )
            continue
        ax.plot([minimum, hi], [i, i], color=GRID, lw=3)
        ax.scatter(minimum, i, color=TEAL, s=52, zorder=3)
        ax.annotate(
            str(minimum),
            (minimum, i),
            xytext=(-8, -3),
            textcoords="offset points",
            ha="right",
            fontsize=10,
        )
        ax.scatter(hi, i, marker="s", color=ORANGE, s=42, zorder=3)
        ax.annotate(
            str(lo) if lo == hi else f"{lo}\u2013{hi}",
            (hi, i),
            xytext=(8, -3),
            textcoords="offset points",
            fontsize=10,
        )
    ax.grid(axis="x", color=GRID, lw=0.7, alpha=0.75)
    ax.set_yticks(range(len(rows)), [r["system"] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(
        "Independent readings per position    ·    doubling scale",
        color=MUTED,
        labelpad=8,
    )


def _trace(ax, row: dict, label: str):
    e = max(
        row["events"], key=lambda v: np.max(np.abs(np.array(v["sensor"]) - v["best"]))
    )
    title = f"{label}     {row['sensor']}   /   {e['name']}"
    _decorate(ax, title)
    x = np.asarray(e["time"])
    ref = np.asarray(e["sensor"])
    for i in e["sampled"]:
        ax.axvline(x[i], color=MUTED, ls=":", lw=1.2)
    ax.plot(x, ref, lw=2.45, color=INK)
    ax.plot(x, e["best"], lw=1.9, ls="--", color=TEAL)
    ax.scatter(
        x[e["sampled"]],
        ref[e["sampled"]],
        facecolor=PAPER,
        edgecolor=INK,
        lw=1.5,
        s=61,
        zorder=3,
    )
    ax.set_xlim(-0.015, 1.015)
    ax.set_ylim(*_limits(ref, np.asarray(e["best"])))
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Elapsed fraction of the event", color=MUTED, labelpad=6)
    ax.grid(axis="y", color=GRID, lw=0.7)


def _limits(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    gap = hi - lo if hi > lo else 1.0
    return lo - 0.08 * gap, hi + 0.08 * gap


def _key(fig: Figure, x: float, y: float, entries: list[tuple[str, str, str]]):
    artists = [
        Line2D(
            [],
            [],
            color=color,
            marker=kind if kind not in ("-", "--") else None,
            markerfacecolor=PAPER if label == "Selected reading" else color,
            ls=kind if kind in ("-", "--") else "none",
            lw=2,
            ms=7,
            label=label,
        )
        for label, color, kind in entries
    ]
    fig.legend(
        handles=artists,
        loc="upper left",
        bbox_to_anchor=(x, y),
        ncol=len(artists),
        frameon=False,
        fontsize=10,
        handletextpad=0.55,
        columnspacing=1.5,
        borderaxespad=0,
    )


def render(data: dict) -> bytes:
    """Display a marginal panel match and the largest grid error for contrast."""
    rows = [d for d in data["cases"] if d["status"] == "linked"]
    if len(rows) != 6:
        raise ValueError("Expected the six linked roles in this report")
    tau = 0.10

    def d(r, k):
        return r["panels"][k]["refined"]["normalized_rms"]["proposed"]

    flip = [r for r in rows if d(r, "2") < tau <= d(r, "grid")]
    worst = max(rows, key=lambda r: d(r, "grid"))
    if len(flip) != 1 or math.isclose(d(worst, "grid"), tau):
        raise ValueError("Expected the registered coverage contrast")
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": INK,
            "axes.titlecolor": INK,
        }
    ):
        fig = Figure(figsize=(13.8, 9.9), dpi=150, facecolor=PAPER)
        canvas = FigureCanvasAgg(fig)
        fig.text(
            0.055,
            0.947,
            "Does the hidden state track the measured quantity?",
            fontsize=24,
            fontweight="semibold",
        )
        fig.text(
            0.055,
            0.904,
            "Six linked roles across nine development systems. "
            "The model and its parameters stay fixed.",
            color=MUTED,
            fontsize=13,
        )
        _distance(fig.add_axes((0.119, 0.568, 0.341, 0.249)), rows, tau)
        _counts(fig.add_axes((0.565, 0.568, 0.38, 0.249)), rows)
        _key(
            fig,
            0.115,
            0.477,
            [("24 selected positions", TEAL, "o"), ("Full grid (7,212)", INK, "D")],
        )
        _key(
            fig,
            0.56,
            0.477,
            [
                ("Primary rule", TEAL, "o"),
                ("Also allowing 1% outside prior mass", ORANGE, "s"),
            ],
        )
        _trace(fig.add_axes((0.119, 0.193, 0.341, 0.184)), flip[0], "C")
        _trace(fig.add_axes((0.565, 0.193, 0.38, 0.184)), worst, "D")
        _key(
            fig,
            0.115,
            0.113,
            [
                ("Sensor in original units", INK, "-"),
                ("Best shared calibration on the full grid", TEAL, "--"),
                ("Selected reading", INK, "o"),
            ],
        )
        fig.text(
            0.055,
            0.052,
            "A uses separate calibrations on each set. "
            "B assumes the archived mean with independent Gaussian "
            "noise of SD 0.10 pilot SDs.",
            fontsize=10.5,
            color=MUTED,
        )
        fig.text(
            0.055,
            0.027,
            "C and D show the event with the largest absolute error "
            "for each example. Agreement alone "
            "cannot establish a causal role.",
            fontsize=10.5,
            color=MUTED,
        )
        out = io.BytesIO()
        canvas.print_png(out)
        return out.getvalue()
