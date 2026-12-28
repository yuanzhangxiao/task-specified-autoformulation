"""Static comparison of measurement support and public reconstruction."""

from __future__ import annotations

import io
import math

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .figure import GRID, INK, MUTED, ORANGE, PAPER, TEAL, _decorate

PASS = "within_and_separated"


def _matrix(ax, rows: list[dict], key: str, title: str):
    _decorate(ax, title)
    for i, r in enumerate(rows):
        ax.axhline(i + 0.5, color=GRID, lw=0.8)
        failed = False
        for j, v in enumerate(r["clean"][key]):
            if failed:
                text, color = "—", MUTED
            elif v["status"] == PASS:
                text, color = "Yes", TEAL
                ax.fill_between(
                    [j - 0.49, j + 0.49], i - 0.47, i + 0.47, color=TEAL, alpha=0.065
                )
            else:
                text = "Miss" if v["status"] == "misses_tolerance" else "Shared"
                color, failed = ORANGE, True
            ax.text(
                j,
                i,
                text,
                color=color,
                ha="center",
                va="center",
                fontsize=10.6,
                fontweight="medium",
            )
    ax.set_xticks(range(4), ["Tracks", "Linear", "Products / lag", "Rates"])
    ax.set_yticks(range(len(rows)), [r["sensor"] for r in rows])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.axhline(-0.5, color=GRID, lw=0.8)


def curves(
    case: dict, design: dict, inferred: np.ndarray, expected: float
) -> list[dict]:
    """Require equality with the separately checked full-grid reconstruction."""
    checks = []
    result = []
    starts = np.cumsum([0, *design["lengths"]])
    for event in case["events"]:
        j = design["events"].index(event["name"])
        x = inferred[starts[j] : starts[j + 1]]
        s = np.asarray(event["sensor"])
        residual = (x - s) / case["unit"]
        checks.extend(residual)
        result.append(
            {
                "name": event["name"],
                "time": np.asarray(event["time"]),
                "sensor": s,
                "fit": np.asarray(event["best"]),
                "derived": x,
                "state_error": (np.asarray(event["best"]) - s) / case["unit"],
                "residual": residual,
                "rms": float(np.sqrt(np.mean(residual**2))),
            }
        )
    if not math.isclose(
        np.sqrt(np.mean(np.square(checks))), expected, abs_tol=1e-9, rel_tol=1e-9
    ):
        raise ValueError("Public reconstruction disagrees with checked grid error")
    return result


def _example(left, right, event):
    _decorate(left, "Measured inversion and two estimates")
    _decorate(right, "Error on the same trajectory")
    x = event["time"]
    left.plot(x, event["fit"], color=TEAL, linewidth=3)
    left.plot(x, event["derived"], color=ORANGE, linestyle=(0, (3, 2)), linewidth=1.35)
    left.scatter(x[::20], event["sensor"][::20], color=INK, s=15, zorder=6, lw=0)
    right.plot(x, event["residual"], color=ORANGE, lw=1.6, ls="--")
    right.plot(x, event["state_error"], color=TEAL, lw=2)
    for ax in (left, right):
        ax.grid(axis="y", color=GRID, lw=0.75)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("Fraction of elapsed time", color=MUTED, labelpad=5)
    left.set_ylabel("Inversion", color=MUTED)
    right.set_ylabel("Error in pilot SDs", color=MUTED)


def render(rows: list[dict], events: list[dict]) -> bytes:
    """Display the event with the largest rate-proxy error, identified as such."""
    with rc_context(
        {"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK}
    ):
        fig = Figure(figsize=(13.5, 10.6), dpi=150, facecolor=PAPER)
        canvas = FigureCanvasAgg(fig)
        fig.text(
            0.046,
            0.949,
            "What a hidden state can explain",
            fontsize=22,
            fontweight="semibold",
        )
        fig.text(
            0.046,
            0.909,
            "A state can track a measured quantity even when another calculation "
            "also reproduces it.",
            fontsize=13,
            color=MUTED,
        )
        _matrix(
            fig.add_axes([0.12, 0.61, 0.34, 0.227]),
            rows,
            "panel",
            "Two selected times per event",
        )
        _matrix(
            fig.add_axes([0.61, 0.61, 0.34, 0.227]),
            rows,
            "grid",
            "All 601 times per event",
        )
        fig.text(
            0.046,
            0.548,
            "Read each row from the left. Tracks requires a fit within 0.10 pilot SD "
            "while a constant fails. Later columns add rivals.",
            color=MUTED,
        )
        fig.text(
            0.046,
            0.522,
            "Yes excludes the indicated rivals as well. Shared means a rival also "
            "fits. Miss means the proposed state fails. A dash means stop.",
            color=MUTED,
        )
        fig.text(
            0.046,
            0.496,
            "Linear includes other fitted states and linear combinations of current "
            "signals. Rates include backward changes and log changes per unit time.",
            color=MUTED,
        )
        fig.add_artist(
            Line2D(
                [0.046, 0.95],
                [0.468, 0.468],
                transform=fig.transFigure,
                lw=1,
                color=GRID,
            )
        )
        e = max(events, key=lambda v: v["rms"])
        fig.text(
            0.046,
            0.42,
            "Why the laser result changes",
            fontsize=16,
            fontweight="semibold",
        )
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color=INK,
                    lw=0,
                    marker="o",
                    ms=5,
                    label="Recorded inversion",
                ),
                Line2D([], [], color=TEAL, lw=2.5, label="Frozen ODE"),
                Line2D(
                    [],
                    [],
                    color=ORANGE,
                    lw=1.7,
                    ls="--",
                    label="Observed photon growth",
                ),
            ],
            loc="center left",
            bbox_to_anchor=(0.391, 0.426),
            ncols=3,
            frameon=False,
            handlelength=1.65,
            handletextpad=0.5,
            columnspacing=1.3,
            fontsize=10.2,
        )
        _example(
            fig.add_axes([0.103, 0.14, 0.36, 0.215]),
            fig.add_axes([0.592, 0.14, 0.36, 0.215]),
            e,
        )
        fig.text(
            0.046,
            0.055,
            f"The example is {e['name']}, the largest growth-rate error among the 12 "
            "events. Each estimate uses one common calibration across events.",
            color=MUTED,
        )
        fig.text(
            0.046,
            0.029,
            "The ODE forecasts from the input. Reconstructing inversion from photon "
            "growth requires the observed output. Dots show every twentieth reading.",
            color=MUTED,
        )
        target = io.BytesIO()
        canvas.print_png(target, metadata={"Software": "Autoformalism"})
        return target.getvalue()
