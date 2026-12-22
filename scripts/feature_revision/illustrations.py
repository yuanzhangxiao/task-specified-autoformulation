"""Offline plots of an already-scored recommendation. No selection takes place."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

INK, ACCENT, OLD, MUTE = "#152d3a", "#007969", "#c25c17", "#506572"
MARKER = '<script type="application/json" id="payload">'


@dataclass(frozen=True)
class Window:
    """An optional time interval for a post-selection illustration."""

    name: str
    lower: float
    upper: float


def load(where: Path) -> dict:
    """Read only the embedded display data. Never run report code."""
    text = (where / "REPORT.html").read_text()
    if text.count(MARKER) != 1:
        raise ValueError("Expected one scored review")
    return json.loads(text.partition(MARKER)[2].partition("</script>")[0])


def series(data: dict, scope: str, arm: str, variant: str, event: str, target: str):
    base = data["packets"][variant]["rows"][event]
    rows = data["phases"][scope]["cases"][variant]
    matches = [x for x in rows.values() if event in x["ids"]]
    if len(matches) != 1 or target not in matches[0]["targets"]:
        raise ValueError("Need one scored schedule and output")
    row = matches[0]
    i = row["ids"].index(event)
    chosen = row["arms"][arm]["id"]
    traces = np.asarray(
        [
            base["t"],
            base["y"][target],
            row["data"]["incumbent"]["curves"][target][i],
            row["data"][chosen]["curves"][target][i],
        ],
        float,
    )
    if not np.all(np.isfinite(traces)) or not np.all(np.diff(traces[0]) > 0):
        raise ValueError("Invalid chart series")
    return traces


def figure(title, caption, width=11, height=7.35):
    fig = Figure(figsize=(width, height), dpi=148, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.08, 0.933, title, fontsize=18, fontweight="bold", color=INK)
    fig.text(0.08, 0.895, caption, fontsize=10.5, color=MUTE)
    return fig


def _axes(ax):
    ax.grid(axis="y", color="#dbe3e3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a3b4bb")
    ax.tick_params(length=0, pad=6, labelsize=9, labelcolor=MUTE)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_formatter("{x:g}")


def _part(ax, traces, window, xlabel, ylabel):
    mask = (traces[0] >= window.lower) & (traces[0] <= window.upper)
    if np.count_nonzero(mask) < 2:
        raise ValueError("Insufficient points in display window")
    xx, actual, old, new = traces[:, mask]
    _axes(ax)
    ax.set_title(window.name, loc="left", fontsize=11.5, pad=10, color=INK)
    ax.plot(xx, actual, lw=2.25, color=INK, label="Observed")
    ax.plot(xx, new, lw=2.05, color=ACCENT, label="Revised")
    ax.plot(xx, old, lw=1.75, color=OLD, ls=(0, (4, 3)), label="Incumbent")
    ax.set(xlim=(xx.min(), xx.max()))
    ax.set_xlabel(xlabel, color=MUTE, fontsize=9.5, labelpad=5)
    ax.set_ylabel(ylabel, color=MUTE, fontsize=9.5, labelpad=7)


def render(
    traces: np.ndarray,
    title: str,
    caption: str,
    xlabel: str,
    ylabel: str,
    windows: list[Window],
    output: Path,
) -> None:
    if len(windows) != 2:
        raise ValueError("Give exactly two zoom windows")
    with rc_context({"text.parse_math": False}):
        fig = figure(title, caption)
        grid = fig.add_gridspec(
            2,
            2,
            left=0.087,
            right=0.962,
            bottom=0.105,
            top=0.802,
            hspace=0.7,
            wspace=0.27,
        )
        full = fig.add_subplot(grid[0, :])
        show = Window("Full schedule", traces[0, 0], traces[0, -1])
        _part(full, traces, show, xlabel, ylabel)
        full.legend(
            loc="lower right",
            frameon=False,
            ncol=3,
            fontsize=10,
            bbox_to_anchor=(1.01, 1.012),
            labelcolor=INK,
        )
        for j, w in enumerate(windows):
            full.axvspan(w.lower, w.upper, facecolor="#def0ee", alpha=0.6, zorder=-2)
            _part(fig.add_subplot(grid[1, j]), traces, w, xlabel, ylabel)
        fig.savefig(output, dpi=148)
        fig.clear()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    for k in ("variant", "event", "target", "title", "caption"):
        cli.add_argument("--" + k, required=True)
    cli.add_argument("--arm", default="single_edit")
    cli.add_argument("--scope", choices=["fitted", "omitted"], default="fitted")
    cli.add_argument("--xlabel", default="Time")
    cli.add_argument("--ylabel")
    cli.add_argument("--window", nargs=3, action="append", required=True)
    cli.add_argument("--output", type=Path, required=True)
    options = cli.parse_args()
    traces = series(
        load(options.report),
        options.scope,
        options.arm,
        options.variant,
        options.event,
        options.target,
    )
    render(
        traces,
        options.title,
        options.caption,
        options.xlabel,
        options.ylabel or options.target,
        [Window(k, float(a), float(b)) for k, a, b in options.window],
        options.output,
    )


if __name__ == "__main__":
    main()
