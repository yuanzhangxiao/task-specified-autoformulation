"""Render all events and the two largest historical mean forecast errors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import release
from scripts.orion_cycles import model
from scripts.orion_single import panel

ORDER = ("event", "group", "single", "full_calibration")
COLORS = ("#D56730", "#7950A2", "#007C77", "#667686")
LABELS = (
    "12 · Event split",
    "12 · Grouped commands",
    "15 · One omitted",
    "16 · Fitted in sample",
)
INK = "#122F46"


def data(args):
    """Use sealed historical and single curves only. Recheck event alignment."""
    single = sealed_read(args.root / "forecasts.json")
    scores = sealed_read(args.root / "scores.json")
    verified = panel.controls(args)
    base, stamp = verified
    if single["artifact_sha256"] != scores["forecasts"] or stamp != scores["controls"]:
        raise ValueError("Changed forecasts")
    rows = {r["trajectory_id"]: r for r in release.packet(args.public)[1]}
    events = scores["events"]
    if not scores["aggregate"]["single"]["covered"] == len(events) == len(rows):
        raise ValueError("Figure requires a complete recorded panel")
    largest = sorted(
        events,
        key=lambda k: -sum(events[k][m]["common_nmse"] for m in ("event", "group")),
    )[:2]
    charts = []
    parent = base["full_calibration"]
    name = parent["target"]
    for k in largest:
        row = rows[k]
        q = inputs(row)
        original = single["records"][k]
        if content_hash(q) != original["request"]:
            raise ValueError("Different public request")
        values = {
            "single": original["waveform"][name],
            "full_calibration": model.predict(parent, q)[name],
        }
        for arm in ("event", "group"):
            values[arm] = base[arm][k][3]["curve"]
        obs = row["targets"][name]
        for arm, y in values.items():
            loss = float(
                np.mean(
                    ((np.asarray(y)[1:] - obs[1:]) / scores["common_output_sd"]) ** 2
                )
            )
            if abs(loss - events[k][arm]["common_nmse"]) > 1.0e-10:
                raise ValueError("Display and score differ")
        charts.append((k, row["time"], obs, values))
    return events, charts


def draw(args):
    """One common vertical error scale and raw response overlays."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    events, charts = data(args)
    fig = plt.figure(figsize=(12.5, 8.4), facecolor="white")
    layout = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.975,
        top=0.79,
        bottom=0.105,
        hspace=0.49,
        wspace=0.15,
        height_ratios=(1.0, 1.06),
    )
    top = fig.add_subplot(layout[0, :])
    axes = [fig.add_subplot(layout[1, k]) for k in range(2)]
    fig.text(
        0.046,
        0.939,
        "Does restoring the other three events recover the response?",
        size=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.046,
        0.90,
        "Same feedback equations throughout. "
        "The 16-event fit uses each response and serves as a calibration check.",
        size=11,
        color=INK,
    )
    styles = ["-", "--", "-", (0, (1.6, 2))]
    keys = sorted(events)
    x = np.arange(len(keys))
    handles = []
    for j, (arm, color, label) in enumerate(zip(ORDER, COLORS, LABELS, strict=True)):
        loss = [events[k][arm]["common_nmse"] for k in keys]
        top.scatter(
            x + (j - 1.5) * 0.165,
            loss,
            s=36,
            color=color,
            zorder=4,
            edgecolors="white",
            linewidths=0.5,
        )
        handles.append(Line2D([0], [0], lw=2.7, color=color, label=label, ls=styles[j]))
    handles.append(Line2D([0], [0], lw=2.5, color=INK, label="Measured"))
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.038, 0.859),
        frameon=False,
        ncols=5,
        fontsize=10,
    )
    top.set_xticks(x, [k.removeprefix("train_") for k in keys])
    top.set_yscale("log")
    top.set_xlim(-0.57, len(keys) - 0.43)
    top.set_ylabel("NMSE · common variance")
    for axis, (key, t, obs, values) in zip(axes, charts, strict=True):
        i = keys.index(key)
        top.axvspan(i - 0.4, i + 0.4, color="#EFF3F7", zorder=0)
        axis.plot(t, obs, color=INK, lw=2.7)
        for j, (arm, color) in enumerate(zip(ORDER, COLORS, strict=True)):
            axis.plot(
                t, values[arm], color=color, ls=styles[j], lw=2 if j == 2 else 1.65
            )
        axis.set_title(key, loc="left", weight="bold", fontsize=12, pad=10, color=INK)
        axis.set_xlabel("Time")
    axes[0].set_ylabel("Signed output")
    for ax in [top, *axes]:
        ax.grid(axis="y", color="#D9E1E9", lw=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#CED7E2")
        ax.tick_params(colors=INK, length=2.5)
    fig.text(
        0.046,
        0.024,
        "Shaded events have the largest mean error across the two 12-event designs. "
        "All scores exclude the initial reading.",
        fontsize=9,
        color=INK,
    )
    for suffix in ("png", "pdf"):
        opts = {"metadata": {"CreationDate": None}} if suffix == "pdf" else {}
        fig.savefig(args.root.parent / ("coverage." + suffix), dpi=180, **opts)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "public", "controls", "grouped", "segments", "v4"):
        parser.add_argument("--" + key, type=Path, required=True)
    draw(parser.parse_args())
