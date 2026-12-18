"""Plot matched insulin levels, their errors and the difference on training data."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

EVENTS = ("train_003", "train_015")
STARTS = tuple(f"p0{p}_with-parent/effects_{start}" for p in (0, 1) for start in (0, 1))
MINUTES = np.arange(30, 301)


def read_pair(source: Path) -> np.ndarray:
    """Read aligned insulin panels in fixed event and observation/start order."""
    rows = {}
    with source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {"event", "minute", "target", "observed", *STARTS}
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError("Missing or duplicate training columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Malformed trajectory row")
            event = row["event"]
            if not re.fullmatch(r"train_[0-9]{3}", event):
                raise ValueError("Only training events are allowed")
            if event not in EVENTS or row["target"] != "I":
                continue
            t = float(row["minute"])
            data = [float(row[key]) for key in ("observed", *STARTS)]
            if not t.is_integer() or not 0 <= t <= 300 or not np.isfinite(data).all():
                raise ValueError("Invalid time or nonfinite insulin data")
            if (event, t) in rows:
                raise ValueError("Duplicate insulin sample")
            rows[event, t] = data
    if any((event, t) not in rows for event in EVENTS for t in MINUTES):
        raise ValueError("Incomplete paired insulin trajectories")
    return np.array([[rows[event, t] for t in MINUTES] for event in EVENTS])


def _range(rmse: np.ndarray) -> str:
    return f"{rmse.min():.3f}\u2013{rmse.max():.3f}"


def render(source: Path, out: Path) -> None:
    """Show one preset start and report error ranges across all four fits."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    data = read_pair(source)
    errors = data[:, :, 1:] - data[:, :, :1]
    delta = data[1] - data[0]
    level_rmse = np.sqrt(np.mean(errors**2, axis=1))
    difference_rmse = np.sqrt(np.mean((errors[1] - errors[0]) ** 2, axis=0))
    k = MINUTES.tolist().index(60)
    ink, muted = "#142f4a", "#4b6376"
    colors = ("#00796b", "#bd5022")
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.3), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.705, top=0.829, bottom=0.152, hspace=0.41)
    fig.text(
        0.025,
        0.935,
        "Why the insulin difference fits",
        color=ink,
        weight="bold",
        size=20,
    )
    fig.text(
        0.025,
        0.89,
        "T2-easy training    •    Fixed example p00, start 0    •    "
        "Insulin in pmol/L    •    Only train_015 includes administered insulin",
        color=muted,
        size=11,
    )
    fig.add_artist(
        Rectangle(
            (0.731, 0.143),
            0.251,
            0.727,
            facecolor="#f0f5f7",
            edgecolor="none",
            zorder=-1,
        )
    )
    fig.text(0.755, 0.831, "At minute 60", color=ink, weight="bold", size=13)

    titles = (
        "Insulin levels",
        "Prediction error   ·   fitted \u2212 observed",
        "Insulin difference   ·   train_015 \u2212 train_003",
    )
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, weight="bold", loc="left", size=11.4, pad=9, color=ink)
        ax.grid(axis="y", color="#dce5eb", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#afbfcb")
        ax.tick_params(length=0, colors=muted, labelsize=9.5, pad=6)
        ax.axvline(60, color="#758ea1", lw=1.1, zorder=1)
        ax.set_xlim(30, 300)
        ax.margins(y=0.12)
    level, error, contrast = axes
    for i, color in enumerate(colors):
        level.plot(MINUTES, data[i, :, 0], c=color, lw=2.1)
        level.plot(MINUTES, data[i, :, 1], c=color, lw=1.8, ls="--")
        error.plot(MINUTES, errors[i, :, 0], c=color, lw=3.4 if i == 0 else 1.6)
        error.scatter(
            60, errors[i, k, 0], color=color, s=48 if i == 0 else 17, zorder=4
        )
    for ax in (error, contrast):
        ax.axhline(0, color="#93a9b8", lw=0.9, zorder=1)
    contrast.plot(MINUTES, delta[:, 0], color=ink, lw=2.7)
    contrast.plot(MINUTES, delta[:, 1], color="#c87b00", lw=1.6, ls="--")
    contrast.set_xticks([30, 60, 90, 120, 150, 180, 210, 240, 270, 300])
    contrast.set_xlabel("Time (min)", color=muted, labelpad=5)
    level.text(
        0.975,
        0.88,
        "Solid   Observed\nDashed   Fitted",
        ha="right",
        va="top",
        transform=level.transAxes,
        color=muted,
        linespacing=1.5,
        size=10,
    )
    for x, label in ((0.883, "Observed"), (0.960, "Fitted")):
        fig.text(x, 0.787, label, color=muted, ha="right", size=10)
    for i, (name, color) in enumerate(zip(EVENTS, colors, strict=True)):
        y = 0.738 - 0.042 * i
        fig.text(0.751, y, name, color=color, size=10.5, weight="bold")
        for x, v in zip((0.883, 0.96), data[i, k, :2], strict=True):
            fig.text(x, y, f"{v:.3f}", ha="right", size=10.7, color=color)
        fig.text(0.752, 0.551 - 0.044 * i, name, color=color, size=11)
        fig.text(
            0.96,
            0.551 - 0.044 * i,
            f"{errors[i, k, 0]:+.3f}",
            ha="right",
            size=12,
            color=color,
            weight="bold",
        )
    fig.text(0.752, 0.455, "The errors nearly cancel.", color=muted, size=10)
    for y, label, color, v in zip(
        (0.32, 0.279, 0.205),
        ("Observed", "Fitted", "Remaining error"),
        (ink, "#a55c00", ink),
        (delta[k, 0], delta[k, 1], delta[k, 1] - delta[k, 0]),
        strict=True,
    ):
        fig.text(
            0.752,
            y,
            label,
            color=color,
            size=11,
            weight="bold" if y == 0.205 else "normal",
        )
        fig.text(
            0.96,
            y,
            f"{v:+.3f}".replace("-", "\u2212"),
            ha="right",
            color=color,
            size=12,
            weight="bold",
        )
    fig.text(
        0.025,
        0.043,
        "Across four fits, minutes 30\u2013300     •     "
        f"Level RMSE  {_range(level_rmse)} pmol/L     •     "
        f"Difference RMSE  {_range(difference_rmse)} pmol/L",
        size=10.5,
        color=muted,
    )
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / "cancellation.png", dpi=155)
    fig.savefig(out / "cancellation.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    render(args.source, args.out)
