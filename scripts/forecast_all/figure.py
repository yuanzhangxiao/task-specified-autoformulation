"""Plot all event losses with separate denominators for the old and new forecasts."""

from __future__ import annotations

import argparse
import math
from io import BytesIO
from pathlib import Path
from statistics import fmean, median
from textwrap import fill

from matplotlib import ticker
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

TEAL, BLUE, INK, BORDER = "#007166", "#365eb0", "#173748", "#d9e3e5"


def _rows(events: list) -> list:
    prior = [e for e in events if e["prior_route"] != "abstain"]
    extra = [e for e in events if e["prior_route"] == "abstain"]
    groups = [
        ("Previously issued", prior, BLUE),
        ("Previously withheld", extra, TEAL),
    ]
    for reason in sorted({r["cause"] for r in extra}):
        group = [r for r in extra if r["cause"] == reason]
        label = reason.replace("_", " ").capitalize()
        groups.append((label, group, TEAL))
    return groups


def _number(x: float) -> str:
    if x == 0:
        return "0"
    return f"{x:.3g}"


def draw(events: list[dict]) -> bytes:
    """Plot each scorable event along with group medians and means."""
    groups = _rows(events)
    n = len(groups)
    fig = Figure(figsize=(12.8, 3.25 + n * 0.63), facecolor="#fff")
    canvas = FigureCanvasAgg(fig)
    fig.text(
        0.035,
        0.936,
        "Forecast error on every omitted training event",
        weight="bold",
        size=21,
        color=INK,
    )
    fig.text(
        0.035,
        0.88,
        "Each dot represents one event. The rows below the line show why "
        "the earlier rule withheld forecasts.",
        size=11,
        color=INK,
    )
    ax = fig.add_axes((0.305, 0.21, 0.452, 0.56))
    observed = [
        r["nmse"]["primary"] for r in events if r["nmse"]["primary"] is not None
    ]
    low = min((x for x in observed if x > 0), default=0.01)
    left = min(-2, math.floor(math.log10(low)))
    limit = 10.0**left
    right = max(0, math.ceil(math.log10(max([1.0, *observed]))))
    ax.set_xscale("log")
    ax.set_xlim(limit * 0.72, 10.0**right * 1.4)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks([])
    step = max(1, math.ceil((right - left) / 7))
    ax.set_xticks([10.0**k for k in range(left, right + 1, step)])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: _number(x)))
    ax.tick_params(labelsize=10, colors=INK, length=0, pad=9)
    ax.grid(True, axis="x", color=BORDER, linewidth=0.85, zorder=-1)
    ax.spines[:].set_visible(False)
    ax.axvline(0.1, color="#ad5b27", linewidth=1.15, linestyle=(0, (3, 2)), zorder=2)
    ax.set_xlabel(
        "Event NMSE on a log scale   ·   lower is better", labelpad=10, color=INK
    )
    for x, lab in [
        (0.035, "Forecasts"),
        (0.29, "Scored / issued"),
        (0.863, "Median"),
        (0.962, "Mean"),
    ]:
        fig.text(
            x,
            0.79,
            lab,
            ha="left" if x < 0.1 else "right",
            fontsize=10,
            weight="bold",
            color=INK,
        )
    for j, (label, seq, color) in enumerate(groups):
        y = 0.77 - (j + 0.5) * 0.56 / n
        scores = [r["nmse"]["primary"] for r in seq if r["nmse"]["primary"] is not None]
        fig.text(
            0.035,
            y,
            fill(label, width=26),
            ha="left",
            va="center",
            fontsize=11,
            weight="bold" if j < 2 else "normal",
            color=INK,
        )
        fig.text(
            0.29,
            y,
            f"{len(scores)} / {len(seq)}",
            ha="right",
            va="center",
            fontsize=11,
            color=INK,
        )
        if j == 2:
            boundary = 0.77 - j * 0.56 / n
            fig.add_artist(
                Line2D(
                    [0.035, 0.965],
                    [boundary, boundary],
                    transform=fig.transFigure,
                    color=BORDER,
                )
            )
        if not scores:
            continue
        offsets = [j + (((i * 17) % 37) - 18) / 62 for i in range(len(scores))]
        ax.scatter(
            [x or limit for x in scores],
            offsets,
            s=19,
            c=color,
            alpha=0.58,
            linewidth=0,
            zorder=3,
        )
        ax.scatter(
            [median(scores) or limit],
            [j],
            s=77,
            c=INK,
            edgecolor="#fff",
            marker="D",
            zorder=4,
        )
        for at, q in [(0.863, median(scores)), (0.962, fmean(scores))]:
            fig.text(
                at,
                y,
                _number(q),
                va="center",
                ha="right",
                color=INK,
                fontsize=11,
                weight="bold" if j < 2 else "normal",
            )
    extra = f" Zero errors placed at {_number(limit)}." if 0.0 in observed else ""
    fig.text(
        0.035,
        0.042,
        "Diamonds show medians. The dashed line marks 0.1. "
        "Each event uses its fitting group's target scales."
        + extra,
        color=INK,
        size=10,
    )
    raw = BytesIO()
    canvas.print_png(raw)
    return raw.getvalue()


def render(root: Path, results: Path) -> Path:
    """Refuse to replace a different figure or mix incompatible inputs."""
    with _lock(root):
        ledger = sealed_read(results / "ledger.json")
        summary = sealed_read(results / "summary.json")
        if summary["ledger"] != ledger["artifact_sha256"]:
            raise ValueError("Wrong ledger for figure")
        pin = locks.pin(
            root,
            {"summary": summary["artifact_sha256"]},
            {"figure": content_hash(Path(__file__).read_text())},
        )
        body = draw(ledger["events"])
        path = root / "forecast-errors.png"
        if path.is_symlink() or (path.exists() and path.read_bytes() != body):
            raise ValueError("Existing figure differs")
        if not path.exists():
            path.write_bytes(body)
        sealed_write(
            root / "manifest.json", {"plan": pin, "plot": content_hash(body.hex())}
        )
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(render(args.out, args.results))
