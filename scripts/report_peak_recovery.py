"""Draw two insulin timing measurements from one sealed fitting-event pair."""

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.run_revision_recovery import ROOT

CASE = "cold-t2-easy-A-15"
INK, MUTED, MODEL = "#142f49", "#526c7c", "#bd491c"


def _signals(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the real matched events, including changes in measured auxiliaries."""
    case = sealed_read(root / "summary.json")["results"][CASE]
    pair = case["arms"]["continued"]["metrics"]["pairs"][0]
    if (pair["on"], pair["off"]) != ("train_015", "train_003"):
        raise ValueError("Unexpected fitting events for the 90 g meal")
    series = pair["series"]
    t = np.asarray(series["time"], dtype=float)
    levels = np.array(
        [
            [series[f"{field}_{event}"] for field in ("observed", "predicted")]
            for event in ("off", "on")
        ],
        dtype=float,
    )
    if (
        t.ndim != 1
        or t.size < 3
        or t[0] != 0
        or t[-1] < 90
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or levels.shape != (2, 2, len(t))
        or not np.isfinite(levels).all()
    ):
        raise ValueError("Expected aligned finite curves covering the first 90 minutes")
    return t, levels[0], levels[1] - levels[0]


def render(root: Path) -> Path:
    """Compare full-meal peak timing with the first 90 minutes of the contrast."""
    from matplotlib.figure import Figure

    t, absolute, difference = _signals(root)
    fig = Figure(figsize=(12.5, 5.1), facecolor="white")
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.73, wspace=0.24)
    fig.text(
        0.07,
        0.91,
        "Insulin after a 90 g carbohydrate meal",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    for axis, curves, title, description, ylabel, end, step in (
        (
            left,
            absolute,
            "A   Meal alone",
            "No insulin infusion   ·   train_003",
            "Plasma insulin (pmol/L)",
            t[-1],
            60,
        ),
        (
            right,
            difference,
            "B   Difference between the two events",
            "With infusion minus without   ·   train_015 \N{MINUS SIGN} train_003",
            "Insulin difference (pmol/L)",
            90,
            15,
        ),
    ):
        axis.set_title(title, pad=27, loc="left", weight="bold", color=INK, size=14)
        axis.text(0, 1.045, description, transform=axis.transAxes, color=MUTED, size=11)
        axis.set_xlabel("Minutes since meal onset", color=INK, labelpad=8, fontsize=11)
        axis.set_ylabel(ylabel, color=INK, labelpad=6, fontsize=11)
        axis.set_xticks(np.arange(0, end + 1, step))
        axis.set_xlim(0, end)
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=MUTED, length=0, pad=6)
        axis.grid(axis="y", color="#dbe4e9", lw=0.8)
        axis.axhline(0, color="#95aab7", lw=1)
        visible = curves[:, t <= end]
        axis.set_ylim(min(0, visible.min() * 1.7), 1.25 * visible.max())
        for y, color, style, name, side in (
            (visible[0], INK, "-", "Observed", 1),
            (visible[1], MODEL, (0, (4, 2)), "Fitted (A-15)", -1),
        ):
            axis.plot(t[t <= end], y, color=color, ls=style, lw=2.4, label=name)
            i = int(y.argmax())
            axis.plot(t[i], y[i], "o", ms=7, mec="white", color=color, zorder=4)
            label = f"{t[i]:g} min"
            if axis is right:
                label += f"  ·  {y[i]:.2f} pmol/L"
            axis.annotate(
                label,
                (t[i], y[i]),
                xytext=(side * 20, 22),
                textcoords="offset points",
                ha="left" if side > 0 else "right",
                color=color,
                fontsize=11,
                weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                arrowprops={"arrowstyle": "-", "color": color, "shrinkB": 5},
            )
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper right",
        ncols=2,
        frameon=False,
        bbox_to_anchor=(0.99, 0.985),
        handlelength=2.7,
        fontsize=12,
        labelcolor=INK,
    )
    path = root / "peak-timing.png"
    fig.savefig(path, dpi=160)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(render(parser.parse_args().root))
