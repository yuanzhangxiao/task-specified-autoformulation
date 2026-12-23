"""Render a paper figure from one released example and every sealed decision.

Illustration only. This module can run after scoring and has no callers in
construction, issuance, or assessment. The example also appears in the reader.
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from scripts.ordered_assessment import storage
from scripts.orion_assessment import records

from . import audit, exhibits, report, task

EXAMPLE = "c1f6a495972b39006fce14cd"
INK, MUTED = "#142d42", "#455e6f"
TEAL, AMBER = "#007368", "#b54b19"
GRID, LIGHT = "#dce5ea", "#e3f2ee"


def _style(ax) -> None:
    for k, spine in ax.spines.items():
        spine.set_visible(k == "bottom")
        spine.set_color(GRID)
    ax.tick_params(length=0, pad=4, colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _pulse(fig: Figure, case: dict) -> None:
    """Show the forecasts as issued, with observations only at actual knots."""
    top = fig.add_axes((0.076, 0.705, 0.426, 0.14))
    out = fig.add_axes((0.076, 0.221, 0.426, 0.405))
    pair = case["pairs"][0]
    t, v = np.array(case["clock"]), np.array(pair["input"])
    changed = np.flatnonzero(v != 0)
    if not len(changed) or changed[-1] == len(t) - 1 or np.any(np.diff(changed) != 1):
        raise ValueError("Illustrate one isolated returning pulse")
    start, stop = t[changed[0]], t[changed[-1] + 1]
    for ax in (top, out):
        _style(ax)
        ax.set_xlim(t[0] - 0.008, t[-1] + 0.008)
        ax.axvspan(start, stop, color=LIGHT, zorder=-2)
        ax.axvline(stop, color=TEAL, linewidth=0.75, linestyle=":")
    top.step(t, v, where="post", color=INK, linewidth=1.7)
    top.set_xticks([])
    top.margins(y=0.19)
    top.set_ylabel("Input Δ")
    top.text(stop + 0.02, 0.68 * max(v), "Inputs agree again", color=TEAL)
    out.scatter(
        t[1:], pair["observed"][1:], color=INK, s=11, label="Measured", zorder=5
    )
    out.step(
        t,
        pair["c"][0],
        where="post",
        color=AMBER,
        linewidth=1.6,
        linestyle="--",
        label="Current only",
    )
    out.plot(t, pair["h"][0], color=TEAL, linewidth=2.0, label="With memory")
    out.set_ylabel("Output Δ")
    out.margins(y=0.09)
    out.set_xlabel("Time since start (fraction of experiment)", labelpad=6)
    out.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.337),
        ncol=3,
        borderaxespad=0,
        frameon=False,
        handlelength=2,
        handletextpad=0.6,
        columnspacing=1.2,
    )


def _matrix(fig: Figure, summary: dict) -> None:
    """Mark loss of the true behavior, distinct from any unresolved result."""
    ax = fig.add_axes((0.658, 0.562, 0.317, 0.25))
    ax.set(xlim=(0, 3), ylim=(0, 3))
    ax.set_axis_off()
    for i, label in enumerate(("None", "Current only", "Memory")):
        ax.text(-0.06, 2.5 - i, label, ha="right", va="center", color=MUTED)
    for j, label in enumerate(("Unresolved", "Effect, lag open", "Memory")):
        ax.text(j + 0.5, 3.21, label, ha="center", color=MUTED)
    matrix = np.asarray(summary["methods"]["graph"]["matrix"])
    for (i, j), count in np.ndenumerate(matrix):
        wrong = j > i and count > 0
        shade = "#fce5d8" if wrong else (LIGHT if j and count else "#f0f3f5")
        ax.add_patch(
            Rectangle((j, 2 - i), 1, 1, facecolor=shade, edgecolor="white", lw=2)
        )
        ax.text(
            j + 0.5,
            2.5 - i,
            str(count),
            va="center",
            ha="center",
            color=AMBER if wrong else INK,
            fontweight="bold",
            fontsize=11,
        )
    wrong = int(np.triu(matrix, k=1).sum())
    fig.text(
        0.552,
        0.512,
        f"Orange cells exclude the true class ({wrong}/{matrix.sum()}).",
        color=AMBER,
        fontsize=8.7,
    )


def _effects(fig: Figure, summary: dict) -> None:
    ax = fig.add_axes((0.699, 0.174, 0.276, 0.17))
    _style(ax)
    ax.axvline(0, color=INK, linestyle=":", lw=1)
    ax.set_yticks([1, 0], ["vs. magnitude", "vs. broad family"])
    ax.set_xticks(
        [-0.05, 0, 0.05, 0.10, 0.15],
        ["\N{MINUS SIGN}0.05", "0", "0.05", "0.10", "0.15"],
    )
    ax.set(xlim=(-0.055, 0.157), ylim=(-0.52, 1.52))
    for i, k in enumerate(["broad", "energy"]):
        row = summary["primary_contrasts"][k]
        a, b = row["interval"]
        m = row["reward_difference"]
        ax.errorbar(
            m,
            i,
            xerr=[[m - a], [b - m]],
            fmt="o",
            markersize=6,
            elinewidth=2,
            capsize=3,
            capthick=1.4,
            color=TEAL if a > 0 else MUTED,
        )
    fig.text(
        0.552,
        0.045,
        "Paired 97.5% intervals across independent designs.",
        color=MUTED,
        fontsize=8.7,
    )


def render(case: dict, summary: dict) -> dict[str, bytes]:
    """Use deterministic SVG identifiers and no time or filesystem metadata."""
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "text.color": INK,
            "axes.labelcolor": INK,
            "svg.hashsalt": "constructed-assessment-v1",
        }
    ):
        fig = Figure(figsize=(10.65, 4.67), dpi=110, facecolor="white")
        title = {"color": INK, "fontsize": 11.3, "fontweight": "bold"}
        fig.text(0.016, 0.932, "A    Predictions after a pulse", **title)
        fig.text(0.552, 0.932, "B    True effect vs. conclusion", **title)
        fig.text(0.552, 0.389, "C    Gain in correct conclusions per system", **title)
        _pulse(fig, case)
        _matrix(fig, summary)
        _effects(fig, summary)
        images = {}
        for suffix in ("svg", "png"):
            buf = BytesIO()
            fig.savefig(
                buf,
                format=suffix,
                dpi=210,
                metadata={"Date": None} if suffix == "svg" else {},
            )
            images["assessment." + suffix] = buf.getvalue()
    return images


def run(folder: Path, root: Path, out: Path) -> dict[str, str]:
    data = audit.load(root, folder)
    summary = storage.read(root / "analysis" / "summary.json", report.SUMMARY)
    row = next(r for r in data.rows if r["id"] == EXAMPLE)
    design = next(d for d in data.private["designs"] if d["block"] == row["block"])
    case = exhibits.casefile(data, row, design, task.settings())
    return {k: records.save(out / k, b) for k, b in render(case, summary).items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
