"""Compare every double-peak observation in a selected public training packet.

The plotting layer is downstream of verification and never feeds construction.
"""

from __future__ import annotations

import argparse
import io
import json
from hashlib import sha256
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_report import dataset

DARK = "#102b45"
BLUE = "#007976"
ORANGE = "#be5c28"
DULL = "#51687a"
GRID = "#dfE7ec"
STYLE = {
    "font.family": "DejaVu Sans",
    "text.color": DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": GRID,
    "axes.labelcolor": DULL,
    "xtick.color": DULL,
    "ytick.color": DULL,
    "text.parse_math": False,
    "pdf.fonttype": 42,
}


def pairs(records: dict, target: str):
    """Use only observed prominence and count to choose the illustrated events."""
    picked = []
    for eid, e in sorted(records.items()):
        seen = e["events"]["peaks"]["selected"].get(target)
        if seen and seen["informative"] and len(seen["observed"]) == 2:
            picked.append((eid, e))
    if not picked:
        raise ValueError("No observed two-peak events")
    return picked


def times(peaks: list[dict]) -> str:
    return ", ".join(f"{p['time']:g}" for p in peaks) or "none"


def _paths(ax, e, mode, key):
    o = e[mode]
    t = np.asarray(e["t"])
    y = e["out"][key]
    s = o["peaks"]["selected"][key]
    old = o["curves"][o["methods"]["prior"]][key]
    new = o["curves"][o["methods"]["selected"]][key]
    ax.grid(axis="y", color=GRID, lw=0.65)
    ax.tick_params(length=0, labelsize=8.3, pad=4)
    ax.plot(t, old, c=ORANGE, lw=1.55, dashes=(4, 2))
    ax.plot(t, new, c=BLUE, lw=2.25)
    ax.plot(t, y, c=DARK, lw=1.15, alpha=0.95)
    for field, color, symbol in (("observed", DARK, "o"), ("predicted", BLUE, "v")):
        p = s[field]
        ax.scatter(
            [v["time"] for v in p],
            [v["value"] for v in p],
            fc="white" if symbol == "o" else color,
            ec=color,
            lw=1.25,
            s=22,
            marker=symbol,
            zorder=5,
        )
    ax.set_xlim(t[0], t[-1])
    ax.set_xmargin(0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 3, 5, 6, 10]))
    good = s["timing_ok"]
    txt = f"Data  {times(s['observed'])}      Revised  {times(s['predicted'])}"
    ax.text(
        0,
        1.035,
        txt,
        transform=ax.transAxes,
        color=BLUE if good else ORANGE,
        ha="left",
        va="bottom",
        fontsize=9.0,
        weight="bold",
    )
    return good


def chart(records, x, y, names, measures, time_unit, caption):
    """Return an aligned before/after view on the same scales within each row."""
    rows = pairs(records, y)
    h = 2.60 * len(rows) + 2.65
    fig = Figure(figsize=(13.4, h), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.028, 1 - 0.43 / h, caption, fontsize=21, weight="bold")
    fig.text(
        0.028,
        1 - 0.74 / h,
        f"All {len(rows)} events with two observed peaks in {names[1].lower()}.  "
        f"Times above the curves are in {time_unit}.",
        fontsize=11.2,
        color=DULL,
    )
    handles = [
        Line2D(
            [],
            [],
            color=DARK,
            marker="o",
            markerfacecolor="white",
            markersize=5,
            lw=1.3,
            label="Observed",
        ),
        Line2D([], [], color=ORANGE, dashes=(4, 2), lw=1.65, label="Earlier model"),
        Line2D(
            [], [], color=BLUE, marker="v", markersize=5, lw=2.25, label="Revised model"
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.028, 1 - 0.86 / h),
        fontsize=10.6,
        borderaxespad=0,
        handlelength=3.3,
        columnspacing=2.6,
    )
    pad = 0.024
    width = 0.263
    left = 0.117
    cols = [("events", x, names[0]), ("events", y, names[1]), ("full", y, names[1])]
    for j, (mode, key, label) in enumerate(cols):
        tx = left + j * (width + pad)
        fig.text(
            tx,
            1 - 1.61 / h,
            f"{label}   ·   {measures[key]}",
            fontsize=12.1,
            weight="bold",
        )
        fig.text(
            tx,
            1 - 1.85 / h,
            "Event omitted from fitting"
            if mode == "events"
            else "All training events used in fitting",
            fontsize=9.7,
            color=DULL,
        )
    for i, (eid, e) in enumerate(rows):
        by = 1 - (4.10 + i * 2.60) / h
        fig.text(0.028, by + 0.87 / h, eid, fontsize=10.8, weight="bold")
        fig.text(0.028, by + 0.64 / h, e["events"]["fold"], fontsize=9, color=DULL)
        prev = None
        for j, (mode, key, _) in enumerate(cols):
            leftmost = left + j * (width + pad)
            ax = fig.add_axes(
                [leftmost, by, width, 1.73 / h], sharey=prev if j == 2 else None
            )
            _paths(ax, e, mode, key)
            prev = ax
            if j == 2:
                ax.tick_params(labelleft=False)
    fig.text(
        0.028,
        0.445 / h,
        "Markers show peaks. Each row uses one vertical scale "
        "for both right-hand panels. "
        "Orange text flags a missed count or timing check.",
        fontsize=9.55,
        color=DULL,
    )
    fig.text(
        0.028,
        0.21 / h,
        f"Horizontal axes show time in {time_unit}. All models roll "
        "out from the measured start and supplied inputs.",
        fontsize=9.55,
        color=DULL,
    )
    return fig


def save(fig, dest: Path, record):
    """Save identical bytes on resume. Never replace an unrelated plot."""
    files = {}
    for fmt in ("png", "pdf"):
        out = io.BytesIO()
        metadata = {"CreationDate": None, "ModDate": None} if fmt == "pdf" else {}
        fig.savefig(out, format=fmt, dpi=148, metadata=metadata)
        files["peaks." + fmt] = out.getvalue()
    with _lock(dest):
        for name, payload in files.items():
            path = dest / name
            if path.exists() and path.read_bytes() != payload:
                raise ValueError("Use a new figure directory")
        paths = {name: sha256(v).hexdigest() for name, v in files.items()}
        for name, payload in files.items():
            path = dest / name
            if not path.exists():
                tmp = dest / (name + ".writing")
                tmp.write_bytes(payload)
                tmp.replace(path)
        return sealed_write(dest / "figure.json", {"data": record, "files": paths})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "labels", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--names", nargs=2, required=True)
    p.add_argument("--time-unit", required=True)
    p.add_argument("--caption", required=True)
    args = p.parse_args()
    if any(
        args.out.resolve().is_relative_to(f.resolve())
        or f.resolve().is_relative_to(args.out.resolve())
        for f in (args.public, args.root, args.labels)
    ):
        raise ValueError("Use an independent destination")
    guide = json.loads(args.labels.read_text())["example"]
    b = args.root
    source = dataset.read(
        b / "joint",
        b / "fresh",
        b / "joint-results",
        [p for p in args.public.iterdir() if p.is_dir()],
        b / "ode-replay",
    )
    rows = source["by"][guide["name"]]
    with mpl.rc_context(STYLE):
        fig = chart(
            rows,
            guide["x"],
            guide["y"],
            args.names,
            guide["units"],
            args.time_unit,
            args.caption,
        )
        record = content_hash(
            [
                source["issued"],
                source["scores"],
                guide,
                args.names,
                args.time_unit,
                args.caption,
            ]
        )
        print(save(fig, args.out, record)["artifact_sha256"])


if __name__ == "__main__":
    main()
