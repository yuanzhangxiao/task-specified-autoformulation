"""Plot independently replayed examples and all paired synthetic forecast errors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash

from . import positive, subset_trial

ARMS = {
    "three_shapes": ("Three fixed", "#b85e13", "--"),
    "proposed": ("Starter + 20B", "#6959bc", "-."),
    "wide": ("Wide", "#00766c", "-"),
    "combined": ("Wide + 20B", "#315f8c", ":"),
}
INK = "#17344d"


def replay(spec: dict, fresh: list[dict], scale: float, expected: float) -> np.ndarray:
    """Show the first schedule only after reproducing the stored full score."""
    model = solver._Rollout(spec["graph"], spec["formula"], ["y"], 8)
    rows = solver._rows(fresh, "train")
    redacted = [
        row.model_copy(
            update={"targets": {"y": (row.targets["y"][0],) * len(row.time)}}
        )
        for row in rows
    ]
    values = model.run(
        [model.record(row) for row in redacted],
        [spec["formula"]["parameters"][key] for key in model.parameters],
    )
    predicted = np.array([y[0] for y, _ in values])
    targets = np.array([r.targets["y"] for r in rows])
    loss = np.mean(((predicted[:, 1:] - targets[:, 1:]) / scale) ** 2)
    if not np.isclose(loss, expected, rtol=1e-10, atol=1e-15):
        raise ValueError("Fresh predictions differ from the saved score")
    return predicted[0]


def _series(records: dict, summaries: dict, system: str) -> dict:
    draws = sorted(
        (tag for tag, row in summaries.items() if row["system"] == system),
        key=lambda tag: summaries[tag]["seed"],
    )
    tag = draws[0]
    setup, fit = records[tag]
    fresh, _ = positive.simulate(
        system, setup["seed"] + subset_trial.OFFSET, subset_trial.SCHEDULES
    )
    if content_hash(fresh) != summaries[tag]["schedule"]:
        raise ValueError("Wrong illustrative schedule")
    errors, curves = {}, {}
    for key in ARMS:
        errors[key] = np.array(
            [summaries[t]["arms"][key]["exhaustive"]["fresh"] for t in draws]
        )
        curves[key] = replay(
            fit["arms"][key]["exhaustive"]["model"],
            fresh,
            setup["scale"],
            errors[key][0],
        )
    return {
        "t": fresh[0]["time"],
        "y": fresh[0]["targets"]["y"],
        "curves": curves,
        "errors": errors,
    }


def draw(cases: dict, path: Path) -> None:
    """Draw two controls chosen in the study design. No curve ranking."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13.5, 8.7), facecolor="#f9faf8")
    fig.text(
        0.055,
        0.933,
        "Do the extra functions predict new trajectories?",
        size=22,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.055,
        0.891,
        "Simulated systems   /   Up to three terms chosen by exhaustive search"
        "   /   Lower NMSE is better",
        size=12,
        color="#415c6c",
    )
    fig.text(
        0.065,
        0.808,
        "First new schedule from the first fit",
        color=INK,
        size=13,
        weight="bold",
    )
    fig.text(
        0.576,
        0.808,
        "Forecast NMSE over 12 training draws",
        color=INK,
        size=13,
        weight="bold",
    )
    lines = [
        Line2D(
            [], [], color=INK, marker="o", ls="", ms=4, label="Generated observations"
        )
    ]
    for name, color, style in ARMS.values():
        lines.append(Line2D([], [], color=color, linewidth=2, ls=style, label=name))
    fig.legend(
        handles=lines,
        bbox_to_anchor=(0.495, 0.889),
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=10.5,
        labelcolor=INK,
    )
    errors = np.concatenate([x for d in cases.values() for x in d["errors"].values()])
    if not np.isfinite(errors).all() or errors.min() <= 0:
        raise ValueError("Log scales require strictly positive finite errors")
    overlap = all(
        np.allclose(d["curves"]["wide"], d["curves"]["combined"])
        for d in cases.values()
    )
    for (name, data), bottom in zip(cases.items(), (0.49, 0.156), strict=True):
        left = fig.add_axes([0.07, bottom, 0.421, 0.245])
        right = fig.add_axes([0.616, bottom, 0.265, 0.245])
        for ax in (left, right):
            ax.set_facecolor("#f9faf8")
            ax.spines[["right", "top", "left", "bottom"]].set_visible(False)
            ax.tick_params(axis="both", colors=INK, labelsize=10, length=0, pad=6)
            ax.set_axisbelow(True)
        left.grid(axis="y", color="#dae3e3", lw=0.8)
        left.set_title(
            name.capitalize(), loc="left", size=12.5, color=INK, weight="bold", pad=10
        )
        left.set_ylabel("Output", color=INK, labelpad=6)
        left.set_xlim(data["t"][0], data["t"][-1])
        for i, (key, (_, color, style)) in enumerate(ARMS.items()):
            left.plot(
                data["t"],
                data["curves"][key],
                color=color,
                ls=style,
                lw=3.2 if key == "wide" else 1.9,
            )
            points = data["errors"][key]
            right.scatter(
                points,
                i + np.linspace(-0.14, 0.14, len(points)),
                s=24,
                color=color,
                alpha=0.55,
                edgecolor="none",
            )
            right.scatter(
                points.mean(),
                i,
                s=66,
                marker="D",
                color=color,
                edgecolor="white",
                linewidth=0.9,
            )
            right.text(
                1.06,
                i,
                format(points.mean(), ".4g"),
                transform=right.get_yaxis_transform(),
                va="center",
                color=color,
                weight="bold",
                size=11,
            )
        left.scatter(data["t"], data["y"], s=9, zorder=5, color=INK, edgecolor="none")
        right.set_xscale("log")
        right.set_ylim(3.6, -0.6)
        right.set_xlim(errors.min() / 2, errors.max() * 2)
        right.minorticks_off()
        right.grid(axis="x", color="#dae3e3", lw=0.8)
        right.set_yticks(range(4), [v[0] for v in ARMS.values()])
        right.text(
            1.06,
            1.055,
            "Mean",
            transform=right.transAxes,
            va="bottom",
            color=INK,
            size=10,
            weight="bold",
        )
    left.set_xlabel("Simulation time", color=INK)
    right.set_xlabel("NMSE on a logarithmic scale", color=INK)
    fig.text(
        0.055,
        0.052,
        "Each dot on the right summarizes 24 new schedules after fitting on ten. "
        "Diamonds show the mean across fits.",
        size=10.5,
        color=INK,
    )
    fig.text(
        0.055,
        0.025,
        ("Wide and wide + 20B overlap in both examples. " if overlap else "")
        + "The same 20B reply was reused across all 12 draws of each system.",
        size=10.5,
        color=INK,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report(root: Path, source: Path, original: Path) -> Path:
    receipt = sealed_read(root / "scores" / "summary.json")
    if receipt != subset_trial.score(root, source, original):
        raise ValueError("Changed scores")
    _, models = subset_trial._verify(root, source, original)
    cases = {
        name: _series(models, receipt["draws"], name)
        for name in ("attenuation", "oscillation")
    }
    path = root / "new-schedules.png"
    draw(cases, path)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "source", "original"):
        cli.add_argument("--" + flag, required=True, type=Path)
    print(report(**vars(cli.parse_args())))
