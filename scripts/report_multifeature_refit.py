"""Plot D-33 retained-start training replays after the multi-feature challenge."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

INK = "#172d45"
SLATE = "#506378"
RULE = "#d7e1e7"

# Insertion order also fixes the legend and table order across repeated runs.
LINES = {
    "Observed": ("Observed", INK, "-", 2.6),
    "Original": ("Original fit", "#b4531e", (0, (4, 2)), 2.0),
    "Timing": ("Curved, timing focused", "#9463af", (0, (1.2, 1.7)), 2.2),
    "Refitted": ("Original, multi-feature", "#3879b4", (0, (6, 1.5, 1.5, 1.5)), 1.9),
    "With curvature": ("Curved, multi-feature", "#008271", "-", 2.1),
}


def _panels(curves: dict, events: dict) -> dict[int, tuple[np.ndarray, dict]]:
    """Check the four unshifted, single-meal trials before drawing any overlay."""
    panels = {}
    for key, event in events.items():
        if not event["group_id"] or event["meal_onset_min"] != 0:
            continue
        dose = round(event["meal_g"])
        if (
            not key.startswith("train_")
            or dose in panels
            or not np.isclose(dose, event["meal_g"])
        ):
            raise ValueError("Expected one training event per unshifted meal size")
        ref = curves["Original"][key]
        time = np.asarray(ref["time"], float)
        if (
            time.ndim != 1
            or len(time) < 3
            or not np.isfinite(time).all()
            or time[0] != 0
            or time[-1] != 300
            or min(np.diff(time)) <= 0
        ):
            raise ValueError("Expected a complete 300-minute training event")
        series = {"Observed": np.asarray(ref["observed"]["I"], float)}
        for name in LINES:
            if name == "Observed":
                continue
            row = curves[name][key]
            y = np.asarray(row["predicted"]["I"], float)
            if (
                y.shape != time.shape
                or not np.isfinite(y).all()
                or series["Observed"].shape != time.shape
                or not np.isfinite(series["Observed"]).all()
                or not np.array_equal(time, row["time"])
                or not np.array_equal(series["Observed"], row["observed"]["I"])
            ):
                raise ValueError("Insulin replays must share times and measurements")
            series[name] = y
        panels[dose] = (time, series)
    if set(panels) != {30, 60, 90, 150}:
        raise ValueError("Expected the D-33 training meal sizes")
    return panels


def _chart(ax: Axes, dose: int, time: np.ndarray, series: dict) -> None:
    """Keep the same horizontal scale for every meal and show the full tail."""
    large = dose == 150
    for key, (label, color, style, width) in LINES.items():
        y = series[key]
        ax.plot(
            time,
            y,
            label=label,
            color=color,
            ls=style,
            lw=width if large else width * 0.83,
        )
        if large:
            i = int(np.argmax(y))
            ax.scatter(time[i], y[i], s=45, color=color, ec="white", zorder=5)
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 1.09 * max(max(a) for a in series.values()))
    ax.set_xticks([0, 60, 120, 180, 240, 300])
    ax.set_title(
        f"{dose} g meal",
        loc="left",
        color=INK,
        fontsize=14 if large else 12,
        weight="bold",
        pad=9,
    )
    ax.tick_params(colors=SLATE, labelsize=10 if large else 9, length=0, pad=6)
    ax.grid(axis="y", color=RULE, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["right", "left", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)


def _table(ax: Axes, time: np.ndarray, series: dict) -> None:
    """Compare sampled maxima and post-initial-sample error in physical units."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(
        "150 g peak and full-curve error",
        loc="left",
        color=INK,
        fontsize=14,
        weight="bold",
        pad=9,
    )
    for x, name in zip((0.65, 0.83, 0.99), ("Minute", "Height", "RMSE"), strict=True):
        ax.text(x, 0.91, name, ha="right", weight="bold", color=SLATE, fontsize=10)
    for i, (key, (label, color, style, width)) in enumerate(LINES.items()):
        y = 0.815 - 0.145 * i
        ax.axhline(y + 0.066, color=RULE, lw=0.8)
        ax.plot([0, 0.079], [y, y], color=color, lw=width, ls=style)
        ax.text(0.097, y, label, va="center", fontsize=10.5, color=INK)
        signal = series[key]
        j = int(np.argmax(signal))
        error = np.sqrt(np.mean((signal[1:] - series["Observed"][1:]) ** 2))
        values = (
            f"{time[j]:g}",
            f"{signal[j]:.1f}",
            "—" if key == "Observed" else f"{error:.1f}",
        )
        for x, v in zip((0.65, 0.83, 0.99), values, strict=True):
            ax.text(x, y, v, ha="right", va="center", fontsize=11, color=INK)
    ax.axhline(0.158, color=RULE, lw=0.8)
    ax.text(0, 0.045, "Height and RMSE are in pmol/L.", fontsize=10, color=SLATE)


def render(curves: dict, events: dict, path: Path) -> None:
    """Show peak timing alongside the rise, height and recovery of plasma insulin."""
    from matplotlib.figure import Figure

    data = _panels(curves, events)
    fig = Figure(figsize=(13, 8.4), facecolor="white")
    fig.text(
        0.068,
        0.931,
        "Insulin trajectories across meal sizes",
        weight="bold",
        fontsize=21,
        color=INK,
    )
    fig.text(
        0.068,
        0.890,
        "D-33   /   Training meals at minute 0   /   Retained start",
        fontsize=11,
        color=SLATE,
    )
    fig.text(
        0.966,
        0.890,
        "Curved models add a squared tissue glucose term.",
        ha="right",
        fontsize=11,
        color=SLATE,
    )
    _chart(fig.add_axes([0.068, 0.465, 0.472, 0.34]), 150, *data[150])
    _table(fig.add_axes([0.59, 0.465, 0.376, 0.34]), *data[150])
    for i, dose in enumerate((30, 60, 90)):
        _chart(
            fig.add_axes([0.068 + i * 0.316, 0.123, 0.266, 0.226]), dose, *data[dose]
        )
    fig.text(
        0.016,
        0.466,
        "Plasma insulin (pmol/L)",
        rotation=90,
        va="center",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.515, 0.049, "Minutes after meal onset", ha="center", color=INK, fontsize=11
    )
    fig.savefig(path, dpi=145)


if __name__ == "__main__":
    from scripts.assess_multifeature_refit import plot_inputs
    from scripts.run_multifeature_refit import ROOT

    output = ROOT / "comparison.png"
    render(*plot_inputs(), output)
    print(output)
