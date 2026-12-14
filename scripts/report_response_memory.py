"""Compare D-33 training trajectories for each supplied delayed drive."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from scripts.report_multifeature_refit import INK, RULE, SLATE

if TYPE_CHECKING:
    from matplotlib.axes import Axes


# Draw in a fixed order even when the results come from parallel workers.
LINES = {
    "Observed": ("Observed", INK, "-", 2.7, None),
    "Original": ("Original fit", "#c45819", (0, (4, 2)), 2.3, None),
    "Gp": ("Lag of plasma glucose", "#0077b6", "-", 1.9, "^"),
    "Gt": ("Lag of tissue glucose", "#834ca8", (0, (5, 2, 1, 2)), 1.9, "s"),
    "autoM0": ("Lag of insulin memory", "#008165", (0, (1.6, 1.6)), 2.1, "o"),
}
TIME = np.arange(301)
ZOOM = (25, 130)


def _panels(curves: dict, events: dict) -> dict[int, dict[str, np.ndarray]]:
    """Require identical readings on the public one-minute grid at every dose."""
    if (
        "Original" not in curves
        or len(curves) < 2
        or curves.keys() - (LINES.keys() - {"Observed"})
    ):
        raise ValueError("Expected Original and one or more known lag sources")
    panels = {}
    for key, event in events.items():
        if not event["group_id"] or event["meal_onset_min"] != 0:
            continue
        dose = round(event["meal_g"])
        if (
            not key.startswith("train_")
            or dose in panels
            or abs(event["meal_g"] - dose) > 1e-6
        ):
            raise ValueError("Expected one training event per unshifted dose")
        series = {}
        for name in LINES:
            if name not in curves:
                continue
            if key not in curves[name]:
                raise ValueError(f"Missing {name} replay of {key}")
            row = curves[name][key]
            obs = np.asarray(row["observed"]["I"], float)
            pred = np.asarray(row["predicted"]["I"], float)
            if name == "Original":
                series["Observed"] = obs
            if (
                row.get("trajectory_id", key) != key
                or not np.array_equal(row["time"], TIME)
                or obs.shape != TIME.shape
                or pred.shape != TIME.shape
                or not np.isfinite([obs, pred]).all()
                or not np.array_equal(obs, series["Observed"])
            ):
                raise ValueError("Unmatched training readings or invalid replay")
            series[name] = pred
        panels[dose] = series
    if set(panels) != {30, 60, 90, 150}:
        raise ValueError("Missing or unexpected training meal sizes")
    return panels


def _chart(ax: Axes, series: dict, dose: int, *, zoom: bool = False) -> None:
    """Use staggered markers so overlapping revisions remain distinguishable."""
    large = dose == 150
    left, right = ZOOM if zoom else (0, 300)
    if large and not zoom:
        ax.axvspan(*ZOOM, color="#e8f1f7", zorder=0)
    for i, (name, values) in enumerate(series.items()):
        label, color, style, width, marker = LINES[name]
        step = 25 if zoom else 60
        ax.plot(
            TIME,
            values,
            label=label,
            color=color,
            ls=style,
            lw=width if large else width * 0.82,
            marker=marker,
            markevery=(i * step // 5, step),
            ms=4.5 if large else 3.8,
            mec="white",
            mew=0.6,
        )
    window = np.asarray(list(series.values()))[:, left : right + 1]
    margin = 0.09 * max(1, np.ptp(window))
    low = window.min() - margin if zoom else min(0, window.min())
    ax.set_ylim(low, window.max() + margin)
    ax.set_xlim(left, right)
    ax.set_xticks([25, 45, 65, 85, 105, 130] if zoom else np.arange(0, 301, 60))
    title = f"{dose} g meal" if not zoom else "150 g meal   ·   Minutes 25 to 130"
    ax.set_title(
        title,
        loc="left",
        color=INK,
        fontsize=14 if large else 12,
        weight="bold",
        pad=10,
    )
    ax.tick_params(colors=SLATE, labelsize=10 if large else 9, length=0, pad=6)
    ax.grid(axis="y", color=RULE, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["right", "left", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)


def render(curves: dict, events: dict, path: Path, *, label: str = "") -> None:
    """Plot the original fit alongside each separate single-state revision."""
    from matplotlib.figure import Figure

    panels = _panels(curves, events)
    fig = Figure(figsize=(13.4, 8.8), facecolor="white")
    fig.text(
        0.068,
        0.939,
        "Insulin response with one added memory state",
        weight="bold",
        fontsize=20,
        color=INK,
    )
    fig.text(
        0.965,
        0.942,
        "D-33   ·   T2 training meals" + ("   ·   " + label if label else ""),
        ha="right",
        fontsize=11,
        color=SLATE,
    )
    full = fig.add_axes([0.068, 0.474, 0.418, 0.305])
    _chart(full, panels[150], 150)
    _chart(fig.add_axes([0.546, 0.474, 0.418, 0.305]), panels[150], 150, zoom=True)
    fig.legend(
        *full.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.516, 0.876),
        ncol=len(panels[150]),
        frameon=False,
        fontsize=10.5,
        labelcolor=INK,
        handlelength=3,
        columnspacing=1.5,
    )
    for i, dose in enumerate((30, 60, 90)):
        _chart(
            fig.add_axes([0.068 + 0.316 * i, 0.12, 0.264, 0.235]), panels[dose], dose
        )
    fig.text(
        0.015,
        0.45,
        "Plasma insulin (pmol/L)",
        rotation=90,
        va="center",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.516, 0.044, "Minutes after meal onset", ha="center", color=INK, fontsize=11
    )
    fig.savefig(path, dpi=165, format="png")
