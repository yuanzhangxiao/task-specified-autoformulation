"""Show the D-33 peak challenge on one previously fitted training event."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.discovery_checks import replay
from autoformalism.staged_topology import content_hash
from scripts import probe_local_peak as pilot

KEY = "cold-t2-easy-D-33"
EVENT = "train_005"
TRIAL = f"{KEY}-slower-0.1"


def curves(root: Path):
    """Verify both immutable vectors and replay the same 150 g training input."""
    (contract, item, train), prior = pilot.intake()[KEY]
    plan = sealed_read(root / "plan.json")
    search = sealed_read(root / "search.json")
    shot = sealed_read(root / "runs" / f"{TRIAL}.json")["result"]
    if (
        search["plan"] != plan["artifact_sha256"]
        or plan["source"] != pilot.FROZEN
        or plan["code"] != pilot.identity()
        or content_hash(shot) != search["runs"][TRIAL]
    ):
        raise ValueError("Changed D-33 trial")
    (row,) = [r for r in train if r["trajectory_id"] == EVENT]
    if pilot.localized(prior)["events"][EVENT]["meal_g"] != 150:
        raise ValueError("Unexpected meal")
    before = prior["fit"]
    results = []
    for fit in (before, before | {"parameters": shot["parameters"]}):
        report = replay(item["spec"], fit, [row], "train", contract)
        if report["reasons"]:
            raise ValueError("Unverified replay")
        results.append(report["curves"][0]["predicted"])
    return np.array(row["time"]), [row["targets"], *results]


def render(root: Path) -> Path:
    from matplotlib.figure import Figure

    t, data = curves(root)
    fig = Figure(figsize=(12, 5.1), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.16, top=0.71, wspace=0.23)
    ink = "#193248"
    fig.text(
        0.075, 0.90, "D-33   /   150 g meal", fontsize=18, weight="bold", color=ink
    )
    fig.text(
        0.075,
        0.835,
        "Training event 005     ·     Same equations, different coefficients",
        color="#485c70",
        fontsize=11,
    )
    for ax, key, title, unit in (
        (axes[0], "I", "A    Plasma insulin", "Insulin (pmol/L)"),
        (axes[1], "Gp", "B    Plasma glucose mass", "Glucose (mg/kg)"),
    ):
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=12, pad=12)
        for record, color, style, label in zip(
            data,
            [ink, "#b9521a", "#007e73"],
            ["-", "--", "-."],
            ["Observed", "Original fit", "Peak-weighted refit"],
            strict=True,
        ):
            y = np.array(record[key])
            ax.plot(t, y, color=color, ls=style, lw=2.1, label=label)
            j = int(np.argmax(y))
            if key == "I":
                dx, dy = {
                    "Observed": (30, -10),
                    "Original fit": (-60, 10),
                    "Peak-weighted refit": (-15, 23),
                }[label]
                ax.scatter(t[j], y[j], s=32, color=color, ec="white", zorder=5)
                ax.annotate(
                    f"{t[j]:g} min",
                    (t[j], y[j]),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    color=color,
                    fontsize=10,
                    weight="bold",
                    arrowprops={"arrowstyle": "-", "color": color},
                )
        ax.set_ylim((0, 710) if key == "I" else (100, 455))
        ax.set_xlim(t[0], t[-1])
        ax.set_xticks(np.arange(0, t[-1] + 1, 60))
        ax.set_xlabel("Minutes after meal onset", color=ink)
        ax.set_ylabel(unit, color=ink)
        ax.grid(axis="y", color="#e2e9ec")
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b6c3cb")
        ax.tick_params(colors=ink)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.964),
        frameon=False,
        handlelength=3,
    )
    path = root / "d33-peak.png"
    fig.savefig(path, dpi=145)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    print(render(cli.parse_args().root))
