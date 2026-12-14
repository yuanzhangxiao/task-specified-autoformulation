"""Display diagnostic insulin forecasts on the fixed D-33 training roster."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.double_peak import pair
from scripts.report_multifeature_refit import INK, RULE, SLATE
from scripts.run_double_peak import ROOT

DOSES = {"train_001": 30, "train_002": 60, "train_003": 90, "train_005": 150}
ROSTER = {*DOSES, *(f"train_{i:03d}" for i in (6, 7, 9, 10, 11, 12, 13, 15))}
TIME = np.arange(301)
STYLES = (
    (INK, "-", 2.7),
    ("#bb5519", (0, (4, 2)), 2.0),
    ("#007d82", "-", 2.1),
    ("#7144ac", (0, (5, 2, 1, 2)), 2.1),
)
SHADE = "#dcecf4"


def panels(display: dict) -> dict:
    """Require the same fitting rows, time grid and readings for all models."""
    if "D-33" not in display or "Observed" in display or not 2 <= len(display) <= 3:
        raise ValueError("Expected D-33 and one or two diagnostic models")
    curves = {key: {} for key in sorted(ROSTER)}
    for name in ("D-33", *sorted(display.keys() - {"D-33"})):
        rows = display[name]
        if len(rows) != len(ROSTER) or {r["trajectory_id"] for r in rows} != ROSTER:
            raise ValueError("Expected exactly the twelve training events")
        for row in rows:
            data = curves[row["trajectory_id"]]
            y = np.asarray(row["observed"]["I"], float)
            p = np.asarray(row["predicted"]["I"], float)
            if (
                not np.array_equal(row["time"], TIME)
                or y.shape != TIME.shape
                or p.shape != TIME.shape
                or not np.isfinite([y, p]).all()
                or not np.array_equal(data.setdefault("Observed", y), y)
            ):
                raise ValueError("Misaligned or invalid insulin replay")
            data[name] = p
    return curves


def _figure(title: str, subtitle: str, series: dict, height=8.7):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(12.7, height), facecolor="white")
    fig.text(0.07, 0.95, title, fontsize=20, color=INK, weight="bold", va="center")
    fig.text(
        0.967,
        0.95,
        "T2  /  Diagnostic training fits",
        ha="right",
        va="center",
        color=SLATE,
        fontsize=11,
    )
    fig.text(0.07, 0.901, subtitle, fontsize=11, color=SLATE)
    handles = [
        Line2D([], [], label=k, color=c, ls=ls, lw=w)
        for k, (c, ls, w) in zip(series, STYLES, strict=False)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.515, 0.855),
        ncol=len(handles),
        frameon=False,
        fontsize=11,
        labelcolor=INK,
        handlelength=3,
    )
    return fig


def _axes(ax, horizontal=False):
    ax.tick_params(labelsize=9.5, colors=SLATE, length=0, pad=6)
    ax.grid(axis="x" if horizontal else "y", color=RULE, lw=0.65)
    ax.set_axisbelow(True)
    ax.spines[["right", "left", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)


def _landmarks(series):
    info = pair(series["Observed"])
    if not info:
        raise ValueError("Expected a measured peak pair")
    return info["minutes"]


def _curve(ax, series, title, *, landmark=False, bands=(), contrast=False):
    _axes(ax)
    ax.set_title(title, loc="left", fontsize=13, color=INK, weight="bold", pad=9)
    for a, b in bands:
        ax.axvspan(a, b, color=SHADE, zorder=0)
    if contrast:
        ax.axhline(0, color=SLATE, lw=0.9)
    for y, (c, ls, w) in zip(series.values(), STYLES, strict=False):
        ax.plot(TIME, y, color=c, lw=w, ls=ls)
    if landmark:
        indices = _landmarks(series)
        ax.scatter(
            indices,
            series["Observed"][indices],
            s=36,
            facecolor="white",
            edgecolor=INK,
            linewidth=1.6,
            zorder=5,
        )
    ax.set_xticks(np.arange(0, 301, 60))
    ax.set_xlim(0, 300)
    ax.margins(y=0.10)
    if not contrast and min(x.min() for x in series.values()) >= 0:
        ax.set_ylim(bottom=0)


def _grid(curves, path, schedules=False):
    if schedules:
        title = "Split meals and administered insulin"
        subtitle = (
            "Shading marks the second meal or insulin exposure.  "
            "The last panel subtracts the 90 g meal without infusion."
        )
    else:
        title = "Insulin after a single meal"
        subtitle = (
            "Circles mark the measured first peak, dip and main peak.  "
            "The vertical scale changes with meal size."
        )
    fig = _figure(title, subtitle, curves["train_001"])
    axes = fig.subplots(2, 2).ravel()
    fig.subplots_adjust(
        left=0.083, right=0.965, top=0.774, bottom=0.105, hspace=0.41, wspace=0.18
    )
    if schedules:
        _curve(
            axes[0],
            curves["train_009"],
            "45 g + 45 g   ·   60 minutes apart",
            bands=[(60, 70)],
        )
        _curve(
            axes[1],
            curves["train_010"],
            "30 g + 60 g   ·   120 minutes apart",
            bands=[(120, 130)],
        )
        on, off = curves["train_015"], curves["train_003"]
        diff = {k: y - off[k] for k, y in on.items()}
        _curve(axes[2], on, "90 g meal with insulin infusion", bands=[(30, 45)])
        _curve(
            axes[3],
            diff,
            "With infusion minus without infusion",
            bands=[(30, 45)],
            contrast=True,
        )
    else:
        for ax, (event, dose) in zip(axes, DOSES.items(), strict=True):
            _curve(ax, curves[event], f"{dose} g meal", landmark=True)
    fig.text(
        0.018,
        0.437,
        "Plasma insulin (pmol/L)",
        rotation=90,
        va="center",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.52, 0.038, "Minutes after meal onset", ha="center", color=INK, fontsize=11
    )
    fig.savefig(path, dpi=150)


def _dips(curves, path):
    """Display observed detail and each model's change at the same two times."""
    first = curves["train_001"]
    fig = _figure(
        "The dip before the main peak",
        "Shading marks the dip.  Negative change means a fall over that interval.",
        first,
        height=10.7,
    )
    for x, title in (
        (0.104, "Observed insulin (pmol/L)"),
        (0.605, "Change over the shaded interval (pmol/L)"),
    ):
        fig.text(x, 0.796, title, color=INK, fontsize=12, weight="bold")
    for i, (event, dose) in enumerate(DOSES.items()):
        bottom = 0.635 - 0.181 * i
        s = curves[event]
        y = s["Observed"]
        a, b, _ = _landmarks(s)
        lo, hi = max(a - 3, 0), min(b + 3, len(y) - 1)
        ax = fig.add_axes([0.104, bottom, 0.30, 0.132])
        _axes(ax)
        ax.axvspan(a, b, color=SHADE, zorder=0)
        ax.plot(TIME[lo : hi + 1], y[lo : hi + 1], color=INK, lw=2.1)
        ax.scatter([a, b], y[[a, b]], s=30, facecolor="white", edgecolor=INK, zorder=4)
        ax.set_xticks([a, b])
        ax.set_xlim(lo, hi)
        ax.margins(y=0.15)
        fig.text(
            0.013,
            bottom + 0.066,
            f"{dose} g",
            weight="bold",
            color=INK,
            fontsize=12,
            va="center",
        )
        bx = fig.add_axes([0.605, bottom, 0.35, 0.132])
        _axes(bx, horizontal=True)
        delta = [v[b] - v[a] for v in s.values()]
        span = max(1, max(0, *delta) - min(0, *delta))
        bx.axvline(0, color=SLATE, lw=0.8)
        for j, (d, (c, _, _)) in enumerate(zip(delta, STYLES, strict=False)):
            bx.plot([0, d], [j, j], lw=2.5, color=c)
            bx.scatter([d], [j], color=c, s=28, zorder=4)
            bx.annotate(
                f"{d:+.2f}",
                (d, j),
                xytext=((8 if d >= 0 else -8), 0),
                textcoords="offset points",
                va="center",
                ha="left" if d >= 0 else "right",
                color=c,
                fontsize=10,
                weight="bold",
            )
        bx.set_xlim(min(0, *delta) - 0.28 * span, max(0, *delta) + 0.28 * span)
        bx.set_yticks(range(len(s)), list(s))
        bx.set_ylim(len(s) - 0.5, -0.5)
    fig.text(
        0.254,
        0.037,
        "Minutes after meal onset",
        ha="center",
        fontsize=10.5,
        color=SLATE,
    )
    fig.text(
        0.78,
        0.037,
        "Each row uses its own scale.",
        ha="center",
        fontsize=10.5,
        color=SLATE,
    )
    fig.savefig(path, dpi=150)


def render(display: dict, root: Path) -> None:
    """Plot all displayed alternatives without selecting by quality."""
    curves = panels(display)
    _grid(curves, root / "meals.png")
    _dips(curves, root / "dips.png")
    _grid(curves, root / "schedules.png", schedules=True)


def targets(display, path):
    """Show the effect of protecting all targets for the first start."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    panels(display)
    data = {
        label: {r["trajectory_id"]: r for r in rows} for label, rows in display.items()
    }
    fig = Figure(figsize=(13.5, 11.0), facecolor="white")
    fig.text(
        0.065,
        0.944,
        "What happens to glucose and disposal?",
        color=INK,
        weight="bold",
        fontsize=20,
    )
    fig.text(
        0.065,
        0.905,
        "Training forecasts from start A. "
        "Only this start passed both the dip and per-output limits.",
        fontsize=12,
        color=SLATE,
    )
    handles = [
        Line2D([], [], label=name, color=c, ls=ls, lw=w)
        for name, (c, ls, w) in zip(("Observed", *data), STYLES, strict=True)
    ]
    fig.legend(
        handles=handles,
        ncol=4,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.889),
    )
    for row, (key, dose) in enumerate(DOSES.items()):
        for col, (target, title) in enumerate(
            (("I", "Insulin"), ("Gp", "Plasma glucose"), ("U", "Disposal"))
        ):
            ax = fig.add_axes([0.08 + col * 0.312, 0.656 - row * 0.194, 0.262, 0.148])
            _axes(ax)
            if col == 0:
                ax.set_ylabel(
                    f"{dose} g", labelpad=12, color=INK, fontsize=12, weight="bold"
                )
            if row == 0:
                ax.set_title(title, pad=12, color=INK, fontsize=14, weight="bold")
            truth = np.asarray(data["D-33"][key]["observed"][target])
            ys = [truth]
            for entries in data.values():
                if not np.array_equal(truth, entries[key]["observed"][target]):
                    raise ValueError("Different target readings")
                ys.append(entries[key]["predicted"][target])
            if np.shape(ys) != (4, len(TIME)) or not np.isfinite(ys).all():
                raise ValueError("Invalid target forecast")
            for y, (c, ls, w) in zip(ys, STYLES, strict=True):
                ax.plot(TIME, y, color=c, ls=ls, lw=w * 0.84)
            ax.set_xlim(0, 300)
            ax.set_xticks(np.arange(0, 301, 60))
    fig.text(
        0.51,
        0.021,
        "Minutes from meal onset    /    Each output uses benchmark units.",
        ha="center",
        fontsize=11,
        color=SLATE,
    )
    fig.savefig(path, dpi=140)


def first_start(summary, root):
    from scripts import run_double_peak as f

    guarded = summary["models"]["meal3"]["modes"]["paired"]["branches"]["retained"]
    if not guarded["passed"] or not guarded["attempt"]["terminal_matches"]:
        raise ValueError("Missing first-start demonstration")
    case = f.dp.edit(f.intake()[0], "meal3")
    targets(
        {
            "D-33": summary["display"]["D-33"],
            "Cascade": summary["display"]["Cascade A"],
            "Cascade with output limits": list(
                f.original._curves(case, guarded["parameters"]).values()
            ),
        },
        root / "outputs.png",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    summary = sealed_read(args.root / "summary.json")
    render(summary["display"], args.root)
    first_start(summary, args.root)
    for mode in ("paired", "ten", "one", "strict"):
        if mode in summary["alternative_displays"]:
            folder = args.root / mode
            folder.mkdir(exist_ok=True)
            render(summary["alternative_displays"][mode], folder)
