"""Render the cascade and its disposal repair on all twelve fitting events."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_double_peak import INK, RULE, SLATE, TIME

ROOT = Path("output/orion-cascade-disposal-20261214-v2")
# The two 90 g shifts, split meals and infusion have distinct onset times.
# Keep absolute simulation time in every panel.
EVENTS = {
    "train_001": "30 g",
    "train_002": "60 g",
    "train_003": "90 g",
    "train_005": "150 g",
    "train_006": "90 g at minute 60",
    "train_007": "90 g at minute 120",
    "train_009": "45 + 45 g, 60 min apart",
    "train_010": "30 + 60 g, 120 min apart",
    "train_015": "90 g with insulin infusion",
    "train_011": "No meal, lower initial glucose",
    "train_012": "No meal, higher initial glucose",
    "train_013": "No meal, lower initial insulin",
}
CHANNELS = {
    "I": ("Plasma insulin", "pmol/L"),
    "Gp": ("Plasma glucose", "mg/kg"),
    "U": ("Glucose disposal", "mg/kg/min"),
}
STYLES = {
    "Observed": (INK, "-", 2.6),
    "D-33": ("#b95a1f", (0, (5, 2)), 2.0),
    "Cascade": ("#7850a7", (0, (4, 1.7, 1, 1.7)), 2.0),
    "Repaired": ("#008075", "-", 2.2),
}
NAMES = ("D-33", "Cascade A", "Cascade B", "Repaired A", "Repaired B")


def align(display: dict) -> dict:
    """Verify the roster, observations and clocks before pairing by event ID."""
    if set(display) != set(NAMES):
        raise ValueError("Expected D-33 and both cascade and repair starts")
    curves = {key: {channel: {} for channel in CHANNELS} for key in EVENTS}
    for name in NAMES:
        rows = display[name]
        if len(rows) != len(EVENTS) or {r["trajectory_id"] for r in rows} != set(
            EVENTS
        ):
            raise ValueError("Expected the twelve original fitting events")
        for row in rows:
            if not np.array_equal(row["time"], TIME):
                raise ValueError("Different observation grid")
            for channel, values in curves[row["trajectory_id"]].items():
                obs = np.asarray(row["observed"][channel], float)
                pred = np.asarray(row["predicted"][channel], float)
                if (
                    obs.shape != TIME.shape
                    or pred.shape != TIME.shape
                    or not np.isfinite([obs, pred]).all()
                    or not np.array_equal(values.setdefault("Observed", obs), obs)
                ):
                    raise ValueError("Different or invalid target series")
                values[name] = pred
    return curves


def series(values: dict, start: str) -> dict:
    """Draw a shared forecast once when the repair leaves it unchanged."""
    data = {k: values[k if k in values else f"{k} {start}"] for k in STYLES}
    if np.allclose(data["Cascade"], data["Repaired"], rtol=0, atol=1e-7):
        del data["Repaired"]
    return data


def _figure(title: str, subtitle: str, start: str, height: float):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(13.4, height), facecolor="white")
    fig.text(0.068, 0.941, title, fontsize=21, weight="bold", color=INK)
    fig.text(
        0.963,
        0.947,
        f"T2   /   TRAINING   /   START {start}",
        fontsize=10.5,
        weight="bold",
        ha="right",
        color=SLATE,
    )
    fig.text(0.069, 0.941 - 0.39 / height, subtitle, fontsize=11.6, color=SLATE)
    handles = [
        Line2D(
            [],
            [],
            color=c,
            ls=ls,
            lw=w,
            label=k,
            marker="o" if k == "Observed" else None,
            markersize=5,
            markerfacecolor="white",
            markeredgewidth=1.5,
        )
        for k, (c, ls, w) in STYLES.items()
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.508, 0.941 - 0.79 / height),
        ncol=4,
        frameon=False,
        labelcolor=INK,
        handlelength=3.5,
        fontsize=11,
        columnspacing=2.4,
    )
    return fig


def _plot(ax, data: dict, small: bool = False) -> None:
    """Plot all 301 time samples and mark every twentieth observation."""
    from matplotlib.ticker import MaxNLocator

    for label, y in data.items():
        c, ls, w = STYLES[label]
        ax.plot(TIME, y, lw=w * (0.79 if small else 1.0), color=c, ls=ls)
    ax.plot(
        TIME[::20],
        data["Observed"][::20],
        linestyle="none",
        marker="o",
        color=INK,
        markersize=3.7 if small else 4.6,
        markerfacecolor="white",
        markeredgewidth=1.3,
        clip_on=False,
    )
    ax.set_xlim(0, 300)
    ax.set_xticks(np.arange(0, 301, 60))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4 if small else 5))
    ax.margins(y=0.11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=RULE, lw=0.7)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(length=0, colors=SLATE, labelsize=9.5 if small else 10.5, pad=6)


def _detail(event: dict, start: str, path: Path) -> None:
    """Display the three forecasts and compare their post-initial errors."""
    plotted = {k: series(v, start) for k, v in event.items()}
    same = all("Repaired" not in plotted[k] for k in ("I", "Gp"))
    subtitle = (
        "The repair preserves the insulin and glucose curves. "
        "Only the disposal prediction changes."
        if same and "Repaired" in plotted["U"]
        else "The repair adds a faster disposal response and refits glucose. "
        "The insulin coefficients stay fixed."
    )
    fig = _figure("Response to a 150 g meal", subtitle, start, 9.4)
    rects = [
        (0.078, 0.519, 0.395, 0.236),
        (0.568, 0.519, 0.395, 0.236),
        (0.078, 0.123, 0.885, 0.253),
    ]
    for (key, (title, unit)), rect in zip(CHANNELS.items(), rects, strict=True):
        ax = fig.add_axes(rect)
        data = plotted[key]
        _plot(ax, data)
        ax.set_title(title, loc="left", pad=11, weight="bold", color=INK, fontsize=13.5)
        ax.set_title(unit, loc="right", pad=11, color=SLATE, fontsize=11)
        ax.text(0, -0.29, "RMSE", transform=ax.transAxes, fontsize=10, color=SLATE)
        x = 0.105 if key == "U" else 0.147
        for k, y in data.items():
            if k == "Observed":
                continue
            rmse = float(np.sqrt(np.mean((data["Observed"][1:] - y[1:]) ** 2)))
            name = "Cascade and repaired" if k == "Cascade" and len(data) == 3 else k
            ax.text(
                x,
                -0.29,
                f"{name}   {rmse:.3g}",
                transform=ax.transAxes,
                fontsize=10.5,
                color=STYLES[k][0],
                weight="bold",
            )
            x += 0.241 if key == "U" else 0.285
    fig.text(
        0.521,
        0.018,
        "Minutes after meal onset    /    RMSE covers minutes 1 to 300.",
        ha="center",
        color=SLATE,
        fontsize=10.7,
    )
    fig.savefig(path, dpi=160)


def _overview(curves: dict, start: str, path: Path) -> None:
    """Show the disposal fit on each event, with its own vertical scale."""
    fig = _figure(
        "Glucose disposal across all 12 events",
        "Scales vary. Shading marks a delayed meal or insulin infusion.",
        start,
        11.6,
    )
    axes = fig.subplots(4, 3).ravel()
    fig.subplots_adjust(
        left=0.082, right=0.962, top=0.818, bottom=0.071, wspace=0.236, hspace=0.566
    )
    for ax, (key, title) in zip(axes, EVENTS.items(), strict=True):
        values = series(curves[key]["U"], start)
        _plot(ax, values, small=True)
        ax.set_title(title, loc="left", pad=10, weight="bold", color=INK, fontsize=11.5)
        ax.set_title(key[-3:], loc="right", pad=10, color=SLATE, fontsize=9.5)
        if key in ("train_006", "train_009"):
            ax.axvspan(60, 70, color="#dfebf4", zorder=-1)
        elif key in ("train_007", "train_010"):
            ax.axvspan(120, 130, color="#dfebf4", zorder=-1)
        elif key == "train_015":
            ax.axvspan(30, 45, color="#dfebf4", zorder=-1)
    fig.text(
        0.015,
        0.446,
        "Glucose disposal (mg/kg/min)",
        rotation=90,
        va="center",
        color=INK,
        fontsize=11.5,
    )
    fig.text(
        0.52,
        0.019,
        "Minutes from start of trajectory",
        ha="center",
        color=INK,
        fontsize=11.5,
    )
    fig.savefig(path, dpi=160)


def render(display: dict, root: Path) -> None:
    """Give each start its own pair of plots without selecting by performance."""
    curves = align(display)
    for start, suffix in (("A", ""), ("B", "-B")):
        _detail(curves["train_005"], start, root / f"meal150{suffix}.png")
        _overview(curves, start, root / f"disposal-all{suffix}.png")


def after_glucose(source: dict, plan: dict, report: dict) -> dict:
    """Draw the event-weighted continuation only if both starts cleared review."""
    if (
        plan["source"] != source["artifact_sha256"]
        or report["plan"] != plan["artifact_sha256"]
        or not report["agreement"].get("event", {}).get("within_five_percent")
    ):
        raise ValueError("Expected a matched two-start comparison")
    display = dict(source["display"])
    for start in ("A", "B"):
        fit = report["results"]["event"]["Cascade " + start]
        if fit["review"]["issues"] or not fit["at_terminal"]:
            raise ValueError("Unqualified glucose continuation")
        display["Repaired " + start] = fit["review"]["curves"]
    return display


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument(
        "--glucose",
        action="store_true",
        help="Plot the subsequent event-weighted glucose refit.",
    )
    args = cli.parse_args()
    source = sealed_read(args.root / "summary.json")
    if args.glucose:
        root = args.root / "glucose"
        render(
            after_glucose(
                source,
                sealed_read(root / "plan.json"),
                sealed_read(root / "summary.json"),
            ),
            root,
        )
    else:
        render(source["display"], args.root)
