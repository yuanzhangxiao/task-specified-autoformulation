"""Draw the learned allocation and its paired comparisons from locked tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records as r

from . import calibrate, market, routes, study
from .statistics import SIMULATED

INK = "#112f42"
TEXT = "#40576a"
LIGHT = "#e3eaee"
SHARED = "#9aaeba"
NUMERIC = "#37659e"
GUIDED = "#a54814"
GREEN = "#007566"


def decisions(tree: dict, schedule=(), answers=()):
    """Decode the calibrated lead tests. Refuse to mislabel another policy."""
    if "ask" in tree:
        if tree["ask"] != "guided_leads" or not schedule:
            raise ValueError("This figure requires a lead-based decision tree")
        for side in ("yes", "no"):
            yield from decisions(
                tree[side], schedule, (*answers, (len(schedule), side))
            )
    else:
        part = (*schedule, tree["d"])
        if "next" in tree:
            yield from decisions(tree["next"], part, answers)
        else:
            if len(part) != 4 or part[0] != 4 or market.WIDTH != 6:
                raise ValueError("Wrong block structure for the figure")
            yield part, dict(answers)


def counts(table: dict, keys: list[str]) -> list[int]:
    """Use actual branch counts. No seed is an independent sampling unit."""
    paths = table["LF"]["learned"]["paths"]
    ids.exact(paths, {str(s) for s in r.SEEDS})
    for p in paths.values():
        if set(p) - set(keys) or sum(p.values()) != table["n"] or min(p.values()) < 0:
            raise ValueError("Unaccounted schedule")
    return [sum(p.get(k, 0) for p in paths.values()) for k in keys]


def contrasts(stats: dict, routing: dict):
    """Use the registered whole-system intervals, including schedule exchange."""
    primary = stats["LF"]["method"]["learned"]["primary"]
    mix = routing["LF"]["learned"]["error"]
    if not np.isclose(mix["online"], primary["error"], atol=1e-14, rtol=1e-14):
        raise ValueError("Inconsistent paired error")
    for key, label in [
        ("s18", "Fixed 18/6"),
        ("D", "Numerical only"),
        ("s00", "Guided from the start"),
        ("mix", "Same schedules, reassigned"),
    ]:
        v = primary["against"][key] if key != "mix" else mix
        yield label, v["difference" if key == "mix" else "mean"], *v["ci"]


def picture(tree: dict, summary: dict, exchange: dict) -> Figure:
    """Plot the decisions, the paid schedules and the value of using feedback."""
    paths = list(decisions(tree))
    keys = [routes.code(p) for p, _ in paths]
    if len(set(keys)) != len(paths) or len(keys) != 4:
        raise ValueError("Need four distinct lead-based paths")
    devices = set(summary) - {"simulated", *SIMULATED}
    if len(devices) != 1 or set(summary) != set(exchange):
        raise ValueError("Expected one separate group of measured devices")
    panels = ["simulated", *devices]
    freq = [counts(exchange[g], keys) for g in panels]
    if any(exchange[g]["n"] != summary[g]["n"] for g in panels):
        raise ValueError("Different groups")
    n, m = (summary[g]["n"] for g in panels)
    info = list(contrasts(summary["simulated"], exchange["simulated"]))
    fig = Figure(figsize=(11, 6.6), facecolor="white")
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, 1100), ylim=(660, 0))
    a.axis("off")

    def txt(x, y, message, size=9, color=TEXT, weight="normal", align="left"):
        a.text(
            x,
            y,
            message,
            fontsize=size,
            color=color,
            fontweight=weight,
            ha=align,
            va="center",
        )

    def line(y):
        a.plot([32, 1068], [y, y], color=LIGHT, linewidth=0.9)

    txt(32, 31, "How fitting results change the allocation", 17, INK, "bold")
    txt(
        32,
        60,
        "The guided search gives Qwen's latent states and functions priority "
        "for up to two of every six candidates it considers.",
        10,
    )
    txt(32, 101, "Does guidance lead at fit…", 10, INK, "bold")
    for x, color, label in [
        (328, SHARED, "Shared"),
        (447, NUMERIC, "Numerical"),
        (583, GUIDED, "Guided"),
    ]:
        a.add_patch(Rectangle((x, 94), 14, 14, fc=color))
        txt(x + 22, 101, label, 10, INK)
    txt(936, 101, "Runs per schedule", 10, INK, "bold", "center")
    for x, label in zip(
        [68, 152, 236, 386, 498, 610, 722, 876, 1003],
        [
            "6",
            "12",
            "18",
            "Fits 1\u20136",
            "7\u201312",
            "13\u201318",
            "19\u201324",
            "Simulations",
            "Devices",
        ],
        strict=True,
    ):
        txt(x, 131, label, 9, TEXT, "bold", "center")
    line(148)
    for row, (alloc, answers) in enumerate(paths):
        y = 169 + 39 * row
        for k in range(1, 4):
            answer = answers.get(k, "—")
            txt(
                68 + (k - 1) * 84,
                y,
                answer.capitalize(),
                10,
                GUIDED if answer == "yes" else TEXT,
                "normal",
                "center",
            )
        for block, q in enumerate(alloc):
            for pos in range(6):
                shade = (
                    SHARED if not block and pos < 4 else NUMERIC if pos < q else GUIDED
                )
                a.add_patch(
                    Rectangle((339 + block * 112 + pos * 16, y - 8.5), 14, 17, fc=shade)
                )
        for x, totals in zip([876, 1003], freq, strict=True):
            txt(x, y, f"{totals[row]} / {sum(totals)}", 10, INK, "normal", "center")
        line(y + 19)
    txt(
        32,
        326,
        "A lead requires a lower best internal NMSE by more than the tolerance. "
        "A dash means no decision at that point.",
    )
    txt(
        32,
        348,
        f"Each square costs one fit. Each of the {n} simulations and "
        f"{m} devices was run with both proposal seeds.",
    )
    txt(32, 393, "How much does the choice matter?", 13, INK, "bold")
    txt(
        32,
        421,
        "Mean held-out NMSE on simulations, adaptive minus comparison. "
        "Negative values favor the adaptive rule.",
        10,
    )
    axis = fig.add_axes([330 / 1100, 84 / 660, 440 / 1100, 132 / 660])
    axis.axvline(0, color=SHARED, linewidth=1, linestyle="--")
    axis.set_ylim(3.5, -0.5)
    axis.set_yticks([])
    axis.spines[:].set_visible(False)
    bound = float(np.max(np.abs([row[1:] for row in info]))) or 1
    axis.set_xlim(-bound * 1.12, bound * 1.12)
    axis.set_xticks([-bound, 0, bound], [f"\u2212{bound:.3g}", "0", f"+{bound:.3g}"])
    axis.tick_params(axis="x", length=0, labelsize=9, labelcolor=TEXT)
    for j, (name, delta, lo, hi) in enumerate(info):
        shade = GREEN if j == 0 else NUMERIC
        axis.plot([lo, hi], [j, j], lw=2, color=shade)
        axis.plot(delta, j, "o", markersize=7, color=shade, mec="white", mew=0.9)
        y = 660 - 84 - 132 + (j + 0.5) * 33
        txt(32, y, name, 10, INK, "bold" if j == 0 else "normal")
        txt(
            1068,
            y,
            f"{delta:+.5f}   [{lo:+.5f}, {hi:+.5f}]",
            9.4,
            shade,
            "bold" if j == 0 else "normal",
            "right",
        )
    line(614)
    txt(
        32,
        636,
        "Bars show paired 95% bootstrap intervals over systems. "
        "Reassignment keeps the schedule counts and ignores fitting results.",
    )
    return fig


def draw(root: Path, pin: str, dest: Path):
    """Validate the original comparison and keep the drawing independent of fitting."""
    check = ids.read(root / "exchange.json", pin)
    main = ids.read(root / "outcomes.json", check["outcomes"])
    summary = ids.read(root / "fresh-summary.json", main["primary"])
    _, plans = calibrate.open_policies(root / "calibration", study.POLICY_PIN)
    tree = plans["LF"][calibrate.FULL]["learned"]["policy"]
    with rc_context(
        {"font.family": "DejaVu Sans", "svg.hashsalt": "alloc", "svg.fonttype": "path"}
    ):
        fig = picture(tree, summary["tables"], check["tables"])
        dest.mkdir(exist_ok=True, parents=True)
        fig.savefig(dest / "allocation.png", dpi=180)
        fig.savefig(dest / "allocation.svg", metadata={"Date": None})
        fig.clear()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("exchange")
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    draw(args.root, args.exchange, args.destination)
