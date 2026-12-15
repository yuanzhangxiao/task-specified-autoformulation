"""Draw paired training trajectories for the D-32 disposal revision."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MEALS = {"train_003": 90, "train_005": 150}
STYLES = (
    ("#506580", (0, (5, 2))),
    ("#A04619", (0, (2, 1.5))),
    ("#007267", "-"),
    ("#70419B", (0, (7, 2, 1, 2))),
    ("#006BA8", (0, (1, 1))),
)


def _matched(curves: dict[str, list[dict]]) -> dict[str, tuple]:
    """Reject unpaired data before a model can be plotted against another event."""
    if not 1 <= len(curves) <= len(STYLES):
        raise ValueError("Expected one to five model curves")
    roster = [r["trajectory_id"] for r in next(iter(curves.values()))]
    if (
        len(roster) != 12
        or len(set(roster)) != len(roster)
        or not MEALS.keys() <= set(roster)
        or not all(k.startswith("train_") for k in roster)
    ):
        raise ValueError("Expected twelve training events including both meals")
    panels = {}
    for label, rows in curves.items():
        if not label.strip() or [r["trajectory_id"] for r in rows] != roster:
            raise ValueError("Unmatched model label or event order")
        for event in MEALS:
            row = rows[roster.index(event)]
            t = np.asarray(row["time"], dtype=float)
            y = np.asarray(row["observed"]["U"], dtype=float)
            p = np.asarray(row["predicted"]["U"], dtype=float)
            if (
                t.ndim != 1
                or len(t) < 2
                or y.shape != t.shape
                or p.shape != t.shape
                or not np.isfinite([t, y, p]).all()
                or not np.all(np.diff(t) > 0)
            ):
                raise ValueError("Invalid disposal series or time grid")
            time, observed, series = panels.setdefault(event, (t, y, {}))
            if not np.array_equal(time, t) or not np.array_equal(observed, y):
                raise ValueError("Different observations or times across models")
            series[label] = p
    return panels


def draw(curves: dict[str, list[dict]], root: Path) -> Path:
    """Render observations and signed errors for one matched start, in label order."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    panels = _matched(curves)
    fig = Figure(figsize=(11.4, 6.6), dpi=180)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex="col", sharey="row", height_ratios=(1.2, 1))
    fig.subplots_adjust(left=0.093, right=0.973, bottom=0.14, top=0.76, hspace=0.16)
    fig.text(
        0.093,
        0.925,
        "D-32   Glucose disposal on two training meals",
        weight="bold",
        fontsize=17,
        color="#172939",
    )
    for j, (event, (t, y, series)) in enumerate(panels.items()):
        top, lower = axes[:, j]
        top.set_title(
            f"{MEALS[event]} g meal    ·    {event}",
            loc="left",
            fontsize=12,
            weight="bold",
            pad=9,
        )
        top.plot(
            t,
            y,
            color="#142636",
            lw=1.1,
            zorder=3,
            label="Observed",
            marker="o",
            markevery=max(1, len(t) // 20),
            ms=3.8,
            markerfacecolor="white",
        )
        lower.axhline(0, color="#748399", lw=1)
        for i, (label, p) in enumerate(series.items()):
            color, style = STYLES[i]
            top.plot(t, p, color=color, ls=style, lw=1.8, label=label)
            lower.plot(t, p - y, color=color, ls=style, lw=1.8)
        lower.set_xlim(t[0], t[-1])
        lower.set_xticks(np.linspace(t[0], t[-1], 6))
        lower.set_xlabel("Time (min)", labelpad=7)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6ED", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axes[0, 0].set_ylabel("Disposal (mg/kg/min)", labelpad=9)
    axes[1, 0].set_ylabel("Error (mg/kg/min)", labelpad=9)
    axes[0, 0].set_ylim(bottom=min(0, axes[0, 0].get_ylim()[0]))
    bound = max(abs(v) for v in axes[1, 0].get_ylim())
    axes[1, 0].set_ylim(-bound, bound)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ncols = len(labels) if sum(map(len, labels)) + 10 * len(labels) < 128 else 3
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.083, 0.9),
        frameon=False,
        ncols=ncols,
        columnspacing=1.5,
        handlelength=3,
    )
    fig.text(
        0.093,
        0.026,
        "Positive errors indicate excess predicted disposal. "
        "Both meals use the same fitted parameters for each model.",
        color="#435568",
        fontsize=10,
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / "D32-protected.png"
    canvas.print_png(path)
    return path


def pointwise(root: Path) -> Path:
    """Show the independent D-32 sensitivity check, separate from arm ranking."""
    from scripts import report_protected_readout as report

    f = report.f
    dest = root / "pointwise"
    summary = f.sealed_read(root / "deterministic.json")
    audit = f.sealed_read(dest / "report.json")
    source = {key: audit[key] for key in ("source", "code")}
    start = f.STARTS[0]
    parent = summary["parents"]["D32"]
    key = parent["protected"]["arms"]["deterministic"]["best_new"]
    label = f"{key}-{start}"
    saved = f.sealed_read(dest / f"{label}.json")
    trial = saved["result"]
    if (
        source["source"] != summary["artifact_sha256"]
        or saved["upstream"] != f.content_hash([source, label])
        or {k: v for k, v in trial.items() if k != "review"} != audit["rows"][label]
        or trial["status"] != "verified_numerically"
    ):
        raise ValueError("Missing or mismatched pointwise replay")
    base = report.run.intake.source()[2]["D32"]["common"]["starts"][start]
    curves = {"Reference": base["curves"]}
    for name, mode, candidate in (
        ("Old square", "original", "square"),
        ("Event limits", "protected", key),
    ):
        row = parent[mode]["candidates"][candidate]["starts"][start]
        curves[name] = report._review(root, row)["curves"]
    curves["Event + max error limits"] = trial["review"]["curves"]
    return draw(curves, dest)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pointwise", type=Path, required=True)
    print(pointwise(cli.parse_args().pointwise))
