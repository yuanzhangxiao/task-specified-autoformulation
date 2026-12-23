"""Manuscript figures from the issued forecasts and verified review tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

NAVY = "#102F40"
COPPER = "#B14322"
TEAL = "#00776B"
GRAY = "#54687A"
GRID = "#DDE6EB"
BLUE = "#3567A1"
LIGHT = "#FEF1E9"
MEASURED = "Observed"
HARD = "Hard model"
EASY = "Easy model"


def _style():
    return mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.7,
            "text.color": NAVY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": GRID,
            "axes.labelcolor": GRAY,
            "axes.labelsize": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 8,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.65,
            "svg.hashsalt": "phase-c-evidence-v1",
            "svg.fonttype": "none",
            "path.simplify": False,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
        }
    )


def _save(fig, folder: Path, name: str):
    fig.savefig(folder / (name + ".svg"), metadata={"Date": None})
    fig.savefig(folder / (name + ".png"), dpi=320)
    plt.close(fig)


def _series(ax, t, observed, hard, easy):
    ax.plot(t, observed, color=NAVY, lw=2.2, label=MEASURED)
    ax.plot(t, hard, color=COPPER, lw=1.7, label=HARD, ls=(0, (5, 2)))
    ax.plot(t, easy, color=TEAL, lw=1.6, label=EASY, ls=(0, (1.5, 1.5)))


def _key(fig, ax, columns=3, y=0.99):
    lines, names = ax.get_legend_handles_labels()
    fig.legend(
        lines,
        names,
        loc="upper center",
        ncol=columns,
        bbox_to_anchor=(0.52, y),
        borderaxespad=0,
        columnspacing=2,
        handlelength=3.2,
        fontsize=9.7,
    )


def failures(folder, events):
    """Use identical output limits, including both observed recoveries."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(8.8, 4.72),
        sharex=True,
        gridspec_kw={"height_ratios": [0.7, 2.7]},
    )
    fig.subplots_adjust(
        left=0.090, right=0.978, bottom=0.127, top=0.82, hspace=0.14, wspace=0.15
    )
    for i, (k, title) in enumerate(
        (
            ("test_fast_frequency", "A   Constant period of 5"),
            ("test_unseen_chirp", "B   Period shortens from 20 to 5"),
        )
    ):
        d = events[k]
        t = d["time"]
        command, out = axes[:, i]
        command.set_title(title, loc="left")
        command.plot(t, d["input"], color=BLUE, lw=1.3)
        command.set(ylim=(-1.12, 1.12), yticks=[-1, 0, 1])
        out.set(
            xlim=(0, 60),
            xticks=np.arange(0, 61, 10),
            ylim=(-12, 6.6),
            yticks=[-10, -5, 0, 5],
            xlabel="Time",
        )
        if i == 0:
            command.set_ylabel("Input")
            out.set_ylabel("Output")
            out.axvspan(20, 25, color=LIGHT, lw=0)
            out.axvspan(45, 50, color=LIGHT, lw=0)
            out.text(
                30, 4, "Two missed recoveries", ha="center", fontsize=9.3, color=COPPER
            )
            for a, b in [(24.5, 23), (49.5, 45)]:
                out.annotate(
                    "",
                    xy=(a, 1.1),
                    xytext=(b, 3.55),
                    arrowprops={"arrowstyle": "->", "color": COPPER, "lw": 0.9},
                )
        else:
            for ax in (command, out):
                ax.axvspan(40, 60, color=LIGHT, lw=0, zorder=-5)
            out.axvline(30, color=GRAY, lw=0.85, ls=(0, (2, 3)))
            out.text(29, 5, "Period reaches 8", ha="right", fontsize=9, color=GRAY)
        _series(out, t, d["measured"], d["forecast"], d["other_forecast"])
    _key(fig, axes[1, 0])
    _save(fig, folder, "fast-inputs")


def _extract(table, tier):
    sub = [r for r in table if f"t2_canonical_named_{tier}" in r["variant"]]
    return np.asarray(
        [[float(r[k]) for k in ("time", "observed", "predicted")] for r in sub]
    ).T


def t2(folder, series):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.95))
    fig.subplots_adjust(left=0.086, right=0.977, bottom=0.195, top=0.72, wspace=0.23)
    for ax, (title, rows) in zip(axes, series.items(), strict=True):
        t, y, h = _extract(rows, "hard")
        z, a, e = _extract(rows, "easy")
        if (
            not np.array_equal(z, t)
            or not np.array_equal(y, a)
            or not (np.diff(z) > 0).all()
        ):
            raise ValueError("T2 designs differ")
        ax.set_title(title, loc="left")
        if ax is axes[0]:
            ax.axvline(37, color=GRAY, lw=0.9, ls=(0, (2, 3)))
            ax.text(43, 28, "Minute 37", color=GRAY, fontsize=8.9)
            ax.set(
                yticks=[-15, -5, 5, 15, 25],
                ylim=(-20, 34),
                ylabel="Difference (pmol/L)",
            )
        else:
            ax.set(
                yticks=[0, 200, 400, 600, 800],
                ylim=(-20, 835),
                ylabel="Insulin (pmol/L)",
            )
        ax.set(xlim=(t[0], t[-1]), xticks=np.arange(0, 301, 60), xlabel="Time (min)")
        _series(ax, t, y, h, e)
    _key(fig, axes[0])
    _save(fig, folder, "insulin")


def states(folder, events, matches):
    """Plot two matched pairs in the *same* normalized internal coordinates."""
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 4.15), sharex=True)
    fig.subplots_adjust(
        left=0.097, right=0.974, top=0.804, bottom=0.136, hspace=0.16, wspace=0.16
    )
    match = next(
        v for v in matches if v["query"] == "test_unseen_chirp" and v["start"] == 45
    )
    pairs = [
        (("test_fast_frequency", 50), ("test_fast_frequency", 55)),
        ((match["query"], match["start"]), (match["match"], match["match_start"])),
    ]
    colors = [BLUE, TEAL, COPPER]
    titles = [
        "A   Last two cycles of the fast sine",
        "B   Fast sweep and closest training window",
    ]
    for j, pair in enumerate(pairs):
        a, b = axes[:, j]
        a.set_title(titles[j], loc="left")
        for i, (key, start) in enumerate(pair):
            event = events[key]
            t = np.array(event["time"])
            idx = (t >= start - 1e-9) & (t <= start + 5 + 1e-9)
            style = "-" if i == 0 else (0, (3, 2.3))
            for col, ink in enumerate(colors):
                a.plot(
                    t[idx] - start,
                    np.array(event["hidden"])[idx, col],
                    color=ink,
                    lw=2.7 if j == 0 and i == 0 else 1.52,
                    ls=style,
                )
                if not j and i:
                    a.plot(
                        t[idx] - start,
                        np.array(event["hidden"])[idx, col],
                        color="white",
                        lw=0.9,
                        ls=style,
                    )
            y = np.asarray(event["measured"])[idx]
            b.plot(t[idx] - start, y - y[0], color=NAVY, lw=1.9, ls=style)
        a.set(ylim=(-1.13, 1.13), yticks=[-1, 0, 1])
        b.set(
            xlim=(0, 5),
            xticks=range(6),
            ylim=(-5.9, 3.6),
            yticks=[-5, -2.5, 0, 2.5],
            xlabel="Time from window start",
        )
        b.axhline(0, lw=0.7, color=GRAY, zorder=0)
    axes[0, 0].set_ylabel("Fitted states")
    axes[1, 0].set_ylabel("Output change")
    handles = [
        Line2D([], [], color=c, lw=2, label=var)
        for var, c in zip(("m", "x", "v"), colors, strict=True)
    ]
    handles += [
        Line2D([], [], color=NAVY, lw=1.8, ls=ls, label=label)
        for label, ls in (("First window", "-"), ("Comparison window", (0, (3, 2.3))))
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        bbox_to_anchor=(0.52, 1),
        borderaxespad=0,
        columnspacing=1.6,
        handlelength=2.6,
    )
    _save(fig, folder, "matched-windows")


def draw(folder: Path, events: dict, matches: list, series: dict):
    """Supply event records only after verifying the corresponding sources."""
    with _style():
        failures(folder, events)
        states(folder, events, matches)
        t2(folder, series)
