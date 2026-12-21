"""Figures based entirely on locked evidence and scored model choices."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import metrics

INK = "#142b39"
LIGHT = "#dfe6ea"
GREEN = "#007763"
RUST = "#b04629"
VIOLET = "#654694"
COLORS = ["#78858d", "#b26c18", VIOLET, GREEN]
NAMES = {
    "bins": "Original",
    "catalog": "Catalog",
    "scores": "Scores",
    "surface": "Surface",
}


def style():
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": LIGHT,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 13,
            "figure.dpi": 110,
            "savefig.dpi": 170,
            "figure.facecolor": "white",
        }
    )


def save(fig, path: Path):
    fig.savefig(path, format="png", bbox_inches="tight", pad_inches=0.21)
    plt.close(fig)


def short(name: str) -> str:
    """Display names only. No modeling decision uses this function."""
    pieces = name.removeprefix("phase_c_")
    for redundant in (
        "_v1",
        "_reset",
        "_rates",
        "_mechanism",
        "_controlled_reactor",
        "_system_task",
        "_unknown_device",
        "_functional",
    ):
        pieces = pieces.replace(redundant, "")
    return (
        pieces.replace("_", " ")
        .capitalize()
        .replace(" cstr", " CSTR")
        .replace("Cstr", "CSTR")
        .replace(" t1", " T1")
        .replace(" t2", " T2")
    )


def compact_panel(records: list, path: Path) -> None:
    """Compare the training diagnostic with paired independent errors per law."""
    if not records or any(
        row[0] not in {"random", "crossed"} or row[0] != records[0][0]
        for row in records
    ):
        raise ValueError("Expected one simulation panel")
    style()
    y = np.arange(len(records))
    labels = [row[2].replace("**2", "²").replace("*", "·") for row in records]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 5.7), gridspec_kw={"wspace": 0.09})
    scores = [
        ("separate_curves", "Separate curves", COLORS[0], "s"),
        ("one_direction", "One direction", VIOLET, "^"),
        ("joint", "Joint polynomial", COLORS[1], "o"),
    ]
    a.axvline(0, color=INK, lw=0.95)
    for j, (key, label, color, shape) in enumerate(scores):
        values = [r[4]["clue"].get(key, np.nan) for r in records]
        a.scatter(
            y=y + 0.15 * (j - 1),
            x=values,
            marker=shape,
            s=23,
            color=color,
            label=label,
            zorder=3,
        )
    a.set_title("What the algorithm estimated", loc="left", fontsize=11)
    a.set_xlabel("Fraction of remaining training error explained")
    a.set_xlim(min(-0.07, a.get_xlim()[0]), 1.08)
    plain = np.asarray([v["plain"] for *_, v, _ in records])
    guided = np.asarray([v["guided"] for *_, v, _ in records])
    b.hlines(y, plain, guided, linewidth=2.3, color=INK, zorder=2)
    b.scatter(
        plain,
        y,
        s=63,
        color="white",
        edgecolors=RUST,
        linewidths=1.55,
        label="Instructions",
        zorder=3,
    )
    b.scatter(guided, y, s=20, color=GREEN, label="Instructions + clues", zorder=4)
    b.set_title("How the selected models forecast", loc="left", fontsize=11)
    b.set_xlabel("NMSE on new schedules  ·  lower is better")
    b.set_xlim(left=-0.027 * max(b.get_xlim()[1], 1e-8))
    for ax in (a, b):
        ax.set_yticks(y, labels if ax is a else [""] * len(y), fontsize=9)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="y", color=LIGHT, lw=0.85)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
        ax.legend(
            frameon=False,
            loc="lower left",
            bbox_to_anchor=(-0.04, 1.082),
            ncol=3,
            fontsize=8.4,
            columnspacing=0.85,
            handletextpad=0.25,
        )
    save(fig, path)


def original(records: list[dict], path: Path) -> None:
    """Select events by maximum absolute disagreement, with the criterion visible."""

    def delta(r):
        a, b = r["loss"]
        return b - a

    picks = [
        ("Largest decrease", min(records, key=delta)),
        (
            "Largest relative increase",
            max(records, key=lambda r: delta(r) / r["loss"][0]),
        ),
        ("Largest absolute increase", max(records, key=delta)),
    ]
    fig, axes = plt.subplots(
        2,
        len(picks),
        figsize=(12, 4.6),
        sharex="col",
        gridspec_kw={"height_ratios": [2.35, 1], "wspace": 0.32, "hspace": 0.20},
    )
    for i, (caption, item) in enumerate(picks):
        ax, lower = axes[:, i]
        rec = item["largest"]
        t = rec["time"]
        start = rec["at"]
        ax.set_title(caption + " in NMSE", loc="left", fontsize=10.8, pad=23)
        subtitle = f"{item['key'][-2:]}    {rec['event']}   ·   {item['target']}"
        ax.text(0, 1.045, subtitle, transform=ax.transAxes, fontsize=9)
        ax.plot(t, rec["observed"], color=INK, label="Observed", lw=1.6)
        ax.plot(t, rec["reference"], color=COLORS[1], label="Three fixed", lw=2.3)
        ax.plot(t, rec["model"], color=GREEN, ls="--", label="20B", lw=1.4)
        gap = rec["model"] - rec["reference"]
        lower.plot(t, gap, color=VIOLET, lw=1.4)
        lower.scatter(t[start], gap[start], color=VIOLET, s=13, zorder=5)
        lower.axhline(0, color=INK, lw=0.85)
        for axis in (ax, lower):
            axis.axvline(t[start], lw=0.8, ls=":", color=VIOLET)
            axis.tick_params(length=0, pad=5, labelsize=9)
            axis.grid(axis="y", color=LIGHT)
        lower.set_xlabel("Time")
        if i == 0:
            ax.set_ylabel("Output")
            lower.set_ylabel("20B - fixed")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    save(fig, path)


def scalar(report: dict, path: Path):
    """Separate absolute differences in NMSE from relative changes."""
    cases = [(k, v) for k, v in report["cases"].items() if v["group"] == "scalar"]
    y = np.arange(len(cases))
    labels = [f"{k[-2:]}   {short(v['name'])}" for k, v in cases]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"wspace": 0.13})
    for ax, method, ref, title in (
        (a, "proposed", "three_shapes", "With starter, vs three fixed additions"),
        (b, "combined", "wide", "With wider library, vs wider library alone"),
    ):
        ax.axvline(0, color=INK, lw=1.2, zorder=1)
        for i, (arm, color) in enumerate(zip(metrics.ARMS, COLORS, strict=True)):
            change = []
            for _, case in cases:
                table = case["arms"]
                before = table[ref]["nmse"]
                change.append(
                    100 * (table[f"{arm}_{method}"]["nmse"] - before) / before
                )
            offset = y + (i - 1.5) * 0.16
            ax.hlines(offset, 0, change, lw=1.5, color=color)
            ax.scatter(change, offset, s=20, c=color, label=NAMES[arm], zorder=4)
        low, high = ax.get_xlim()
        ax.set_xlim(min(-2, low), max(2, high))
        ax.set_yticks(y, labels if ax is a else [""] * len(y), fontsize=9)
        ax.tick_params(axis="y", length=0, pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LIGHT, lw=0.7)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10.8)
        ax.set_xlabel("Change in training NMSE (%)")
    handles, text = a.get_legend_handles_labels()
    fig.legend(
        handles,
        text,
        ncol=4,
        bbox_to_anchor=(0.51, 1.079),
        loc="upper center",
        frameon=False,
    )
    save(fig, path)


def profile(controls: list[tuple[str, dict]], path: Path):
    """Side-by-side evidence cards, omitting any hidden law from the calculations."""
    n = len(controls)
    fig, grid = plt.subplots(
        2,
        n,
        figsize=(4 * n, 5.9),
        squeeze=False,
        gridspec_kw={"height_ratios": [1, 2.7], "hspace": 0.53, "wspace": 0.33},
    )
    cmap = LinearSegmentedColormap.from_list("rate", [RUST, "#fffdf6", GREEN])
    cmap.set_bad("#e8ecf1")
    for j, (name, value) in enumerate(controls):
        ax, heat = grid[:, j]
        surface = value["profiles"]["two"]
        scores = next(
            item for ids, item in value["signed"]["two"] if ids == surface["arguments"]
        )
        names = ("XY", "X²Y", "XY²")
        ax.barh(
            names,
            scores,
            color=[GREEN if s >= 0 else RUST for s in scores],
            height=0.68,
        )
        ax.axvline(0, color=INK, lw=1)
        for i, score in enumerate(scores):
            ax.text(
                0.04 if score < 0 else -0.04,
                i,
                f"{score:+.2f}",
                va="center",
                ha="left" if score < 0 else "right",
                fontsize=9,
            )
        ax.set_title(name, loc="left", fontsize=12.5)
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, 0, 1])
        ax.invert_yaxis()
        vals = np.asarray(surface["relative_rate"], dtype=float)
        heat.imshow(vals, origin="lower", aspect="equal", cmap=cmap, vmin=-1, vmax=1)
        for (x, y), v in np.ndenumerate(vals):
            if np.isfinite(v):
                heat.text(
                    y,
                    x,
                    "0" if abs(v) < 0.005 else f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    color="white" if abs(v) > 0.6 else INK,
                )
        for dim, setter in enumerate((heat.set_yticks, heat.set_xticks)):
            axis = surface["axis"][dim]
            setter(range(len(axis)), [f"{v:.2f}" for v in axis], fontsize=8.5)
        x, y = surface["arguments"]
        heat.set_ylabel("X   (" + x + ")")
        heat.set_xlabel("Y   (" + y + ")")
    save(fig, path)


def transfer(report: dict, path: Path):
    """Show all paired laws with identical numeric axes across comparisons."""
    data = report["metrics"]["exhaustive"]["methods"]
    cases = report["cases"]
    fig, ax = plt.subplots(figsize=(10.5, 6.35))
    y = np.arange(len(cases))
    methods = ["wide", "catalog_combined", "surface_combined"]
    values = np.array([data[k]["cases"] for k in methods])
    ax.hlines(y, values.min(0), values.max(0), color="#aab8bf", lw=1.1, zorder=1)
    for i, (label, mark, c) in enumerate(
        zip(
            ["Wide alone", "Wide + catalog", "Wide + surface"],
            ["s", "D", "o"],
            [INK, COLORS[1], GREEN],
            strict=True,
        )
    ):
        ax.scatter(
            values[i], y + (i - 1) * 0.17, c=c, marker=mark, s=43, label=label, zorder=3
        )
    ax.set_yticks(
        y,
        [c["truth"].replace("**2", "²").replace("*", "·") for c in cases],
        fontfamily="DejaVu Sans Mono",
        fontsize=9.5,
    )
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.tick_params(axis="y", length=0, pad=11)
    ax.grid(axis="x", color=LIGHT, which="major", lw=0.9)
    ax.grid(axis="y", color=LIGHT, which="major", lw=0.45)
    ax.set_axisbelow(True)
    ax.set_xlabel(
        "Mean NMSE on new schedules  ·  logarithmic scale  ·  lower is better",
        labelpad=11,
    )
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    save(fig, path)


def rollouts(records: list[dict], path: Path) -> None:
    """Show all laws on the same schedule, using the same axes within a row."""
    ncols = 3
    rows = (len(records) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        rows,
        ncols,
        figsize=(12.0, 2.35 * rows),
        squeeze=False,
        sharex=True,
        sharey="row",
        gridspec_kw={"hspace": 0.47, "wspace": 0.14},
    )
    for i, ax in enumerate(axes.flat):
        if i >= len(records):
            ax.set_visible(False)
            continue
        record = records[i]
        x = record["traces"]
        for k, label, color, dash in (
            ("wide", "Wide", VIOLET, "-"),
            ("catalog_combined", "Wide + catalog", COLORS[1], "--"),
            ("surface_combined", "Wide + surface", GREEN, "-."),
        ):
            ax.plot(x["time"], x[k], dash, color=color, lw=1.6, label=label)
        ax.scatter(
            x["time"][::3],
            x["observed"][::3],
            s=9,
            color=INK,
            zorder=5,
            label="Simulated observations",
        )
        ax.set_title(
            record["law"].replace("**2", "²").replace("*", "·"),
            loc="left",
            fontfamily="DejaVu Sans Mono",
            fontsize=10,
            pad=7,
        )
        ax.grid(axis="y", color=LIGHT, lw=0.85)
        ax.tick_params(length=0, pad=6, labelsize=9)
        if i % ncols == 0:
            ax.set_ylabel("Output")
        if i // ncols == rows - 1:
            ax.set_xlabel("Time")
    labels, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        labels,
        names,
        ncol=4,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.92),
    )
    save(fig, path)
