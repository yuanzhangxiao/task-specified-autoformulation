"""Render an assignment-level comparison only after verification of score receipts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_release import release

ARMS = ("original", "expanded", "loss")
LABELS = ("Earlier fit", "Restarts with stress checks", "Restarts by training error")
COLORS = ("#7258A6", "#047D78", "#CD592B")


def read(root: Path, public: Path):
    """Load the frozen curves and check the packet and each audit binding."""
    text, rows = release.packet(public)
    study = sealed_read(root / "plan.json")
    if study["config"]["jobs"]["full"]["training"] != content_hash([text, rows]):
        raise ValueError("Different public data")
    scores = sealed_read(root / "reports/scores.json")
    issued = sealed_read(root / "forecasts.json")
    if issued["artifact_sha256"] != scores["forecasts"]:
        raise ValueError("Changed forecast seal")
    panels = {}
    for tag, digest in scores["reports"].items():
        if tag == "full":
            continue
        mode = tag.split("/")[0]
        report = sealed_read(root / "reports" / tag / "audit.json")["value"]
        if content_hash(report) != digest:
            raise ValueError("Changed result")
        for event, item in report["events"].items():
            cases = panels.setdefault(mode, {})
            cases[event] = (
                item,
                issued["records"][tag][event]["values"],
                report["choices"],
            )
    return panels, {r["trajectory_id"]: r for r in rows}


def draw(root: Path, public: Path):
    """All events and a shared example chosen by the earlier model's largest miss."""
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    panels, actual = read(root, public)
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.6), gridspec_kw={"width_ratios": [1.04, 1.38]}
    )
    ink = "#162C40"
    light = "#DCE4EA"
    fig.subplots_adjust(
        left=0.071, right=0.975, bottom=0.115, top=0.784, hspace=0.56, wspace=0.245
    )
    fig.text(
        0.04,
        0.936,
        "One feedback graph, different numerical starts",
        size=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.04,
        0.896,
        "Each forecast uses 12 training events. "
        "The right panels show the largest miss by the earlier fit in each split.",
        size=11,
        color=ink,
    )
    handles = [
        Line2D([0], [0], lw=2.8, color=c, label=label)
        for c, label in zip(COLORS, LABELS, strict=True)
    ]
    handles.append(Line2D([0], [0], lw=2.5, color=ink, label="Observed"))
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.032, 0.853),
        frameon=False,
        ncols=4,
        fontsize=10,
    )
    for (a, b), mode, title in zip(
        axes, ("event", "group"), ("Event split", "Grouped commands"), strict=True
    ):
        data = panels[mode]
        keys = sorted(data)
        x = np.arange(len(keys))
        for j, (arm, color) in enumerate(zip(ARMS, COLORS, strict=True)):
            errors = np.array(
                [data[k][0]["arms"][arm].get("nmse", np.nan) for k in keys]
            )
            a.scatter(
                x + (j - 1) * 0.21,
                errors,
                color=color,
                s=27,
                edgecolors="white",
                linewidths=0.45,
                zorder=3,
            )
        a.set_title(
            title + "   /   omitted-event NMSE",
            loc="left",
            fontsize=12,
            weight="bold",
            color=ink,
            pad=9,
        )
        a.set_yscale("log")
        a.set_xticks(
            x, [k.removeprefix("train_") for k in keys], rotation=51, fontsize=8
        )
        a.set_xlim(-0.7, len(keys) - 0.3)
        worst = max(keys, key=lambda k: data[k][0]["arms"]["original"]["nmse"])
        a.axvspan(
            keys.index(worst) - 0.42,
            keys.index(worst) + 0.42,
            color="#EBF2F5",
            zorder=0,
        )
        r = actual[worst]
        _, values, selection = data[worst]
        t = r["time"]
        b.plot(t, next(iter(r["targets"].values())), lw=2.3, color=ink)
        labels = []
        for s in dict.fromkeys(selection[k] for k in ARMS):
            tied = [i for i, k in enumerate(ARMS) if selection[k] == s]
            if "curve" in values[s]:
                b.plot(
                    t,
                    values[s]["curve"],
                    lw=1.9,
                    color=COLORS[tied[0]],
                    ls=("-", "--", ":")[tied[0]],
                )
            if len(tied) > 1:
                labels.append(
                    " = ".join(("Earlier", "Stress", "Error")[j] for j in tied)
                )
        b.set_title(
            worst + (f"     ({', '.join(labels)})" if labels else ""),
            fontsize=12,
            loc="left",
            color=ink,
            weight="bold",
            pad=9,
        )
        b.set_xlabel("Time", size=9)
        b.set_ylabel("Measured output", size=9)
        for ax in (a, b):
            ax.grid(axis="y", color=light, lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color(light)
            ax.tick_params(colors=ink, length=2.5)
    fig.text(
        0.04,
        0.027,
        "Errors exclude the supplied start and use the fitting-set variance. "
        "Repeated events across splits are dependent. "
        "Full-data diagnostics are excluded.",
        fontsize=9,
        color=ink,
    )
    for fmt in ("pdf", "png"):
        fig.savefig(
            root.parent / ("comparison." + fmt),
            dpi=180,
            metadata={"CreationDate": None} if fmt == "pdf" else None,
        )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--public", type=Path, required=True)
    args = p.parse_args()
    draw(args.root, args.public)
