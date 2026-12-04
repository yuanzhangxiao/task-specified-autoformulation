"""Plot held training-event forecasts and signed errors for a repair portfolio."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def render(path: Path, panels: Sequence[Mapping], target: str, unit: str) -> None:
    """Render comparable measured trajectories and errors using only supplied rows.

    Panels name a training event and carry the time grid, observed target and
    same labelled fitted models. Signed errors are prediction minus observation.
    """
    if not panels or not target:
        raise ValueError("Supply training panels and a target name")
    labels = list(panels[0]["predictions"])
    if not labels:
        raise ValueError("Each panel needs at least one prediction")
    columns = min(2, len(panels))
    rows = (len(panels) + columns - 1) // columns
    fig = Figure(
        figsize=(5.8 * columns, 3.7 * rows + 0.65), dpi=160, layout="constrained"
    )
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(2 * rows, columns, height_ratios=[2.4, 1] * rows)
    colours = ("#126b83", "#a33f51", "#427939", "#7262a4", "#3064a4")
    styles = ("-", "--", "-.", ":")
    label_styles = {}
    for i, name in enumerate(label for label in labels if label != "Parent"):
        label_styles[name] = (colours[i % len(colours)], styles[i % len(styles)])
    label_styles["Parent"] = ("#976321", "--")
    first_curve = first_residual = None
    quantity = f"{target} ({unit})" if unit else target
    error_label = f"Pred. - obs. ({unit})" if unit else "Pred. - obs."

    for i, panel in enumerate(panels):
        event = panel["id"]
        if not isinstance(event, str) or not event.startswith("train_"):
            raise ValueError("Expected a training event")
        time = np.asarray(panel["time"], dtype=float)
        observed = np.asarray(panel["observed"], dtype=float)
        if (
            time.ndim != 1
            or len(time) < 2
            or not np.all(np.diff(time) > 0)
            or observed.shape != time.shape
            or not np.all(np.isfinite(time) & np.isfinite(observed))
        ):
            raise ValueError("Expected finite observations on an increasing time grid")
        forecasts = panel["predictions"]
        if set(forecasts) != set(labels):
            raise ValueError("Every panel must use the same model labels")
        row, col = divmod(i, columns)
        curve = fig.add_subplot(grid[row * 2, col], sharey=first_curve)
        error = fig.add_subplot(
            grid[row * 2 + 1, col], sharex=curve, sharey=first_residual
        )
        if i == 0:
            first_curve, first_residual = curve, error
        curve.plot(time, observed, color="#292929", lw=2.3, label="Observed")
        error.axhline(0, color="#606568", lw=0.7)
        for name in labels:
            predicted = np.asarray(forecasts[name], dtype=float)
            if predicted.shape != time.shape or not np.all(np.isfinite(predicted)):
                raise ValueError(
                    "Expected finite predictions aligned with observations"
                )
            colour, style = label_styles[name]
            curve.plot(time, predicted, color=colour, ls=style, lw=1.5, label=name)
            error.plot(time, predicted - observed, color=colour, ls=style, lw=1.4)
        curve.set_title(event, loc="left", fontsize=11)
        curve.tick_params(labelbottom=False)
        if col == 0:
            curve.set_ylabel(quantity)
            error.set_ylabel(error_label)
        error.set_xlabel("Time")
        for axis in (curve, error):
            axis.grid(axis="y", color="#dddddd", lw=0.6)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=8)
            axis.margins(x=0.02)

    handles, legends = first_curve.get_legend_handles_labels()
    fig.legend(
        handles,
        legends,
        loc="outside upper center",
        ncols=min(5, len(legends)),
        frameon=False,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", facecolor="white")
