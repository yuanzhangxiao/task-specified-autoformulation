"""Build the collaborator figure and portable Markdown from frozen age-group rates."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

NOTE = "CANCER_INCIDENCE_COLLABORATOR_NOTE.md"
FIGURE = "incidence-by-age.png"
MODELS = (
    ("control", "linear-power", "Emergence\u2013conversion", "#5b54a0", "-"),
    ("stock", "growth-exp-1-revision", "One-state accumulation", "#007b79", "-"),
    (
        "control",
        "rate-z-2_1-revision",
        "Saturating precursor fraction",
        "#cb5808",
        "--",
    ),
    ("fresh", "p02-revision", "Tissue-dependent growth", "#2476bd", ":"),
)


def read_rates(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use identical European age groups and preserve the US split at age one."""
    curves = []
    for family, name, *_ in MODELS:
        path = root / "frozen" / f"{family}-2"
        row = json.loads((path / "locked.json").read_text())[name]
        if not curves:
            europe = np.array(row["observed"])
        elif not np.array_equal(europe, row["observed"]):
            raise ValueError("European groups differ across models")
        split = json.loads((path / "split-rates.json").read_text())[name]
        curves.append([*split, *row["predicted"]])
    with (root / "review/us/rates.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    expected = ["<1", *[f"{max(1, i)}-{i + 4}" for i in range(0, 85, 5)], "85+"]
    if [r["age"] for r in rows] != expected:
        raise ValueError("US age groups are missing or reordered")
    us = np.array([float(r["incidence_per_100000"]) for r in rows])
    rates = np.array(curves)
    if europe.shape != (18,) or rates.shape != (4, 20):
        raise ValueError("Expected 18 groups and two predictions below age five")
    if any(not np.isfinite(a).all() or (a < 0).any() for a in (rates, europe, us)):
        raise ValueError("Incidence must be finite and nonnegative")
    return europe, us, rates


def draw(root: Path, destination: Path) -> None:
    """Connect grouped predictions, showing both populations on shared age bands."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    eu, us, rates = read_rates(root)
    fig = plt.figure(figsize=(13, 8.4))
    grid = fig.add_gridspec(
        2,
        3,
        left=0.076,
        right=0.978,
        top=0.795,
        bottom=0.066,
        height_ratios=(1.32, 1),
        hspace=0.46,
        wspace=0.25,
    )
    ink, muted = "#112e40", "#456073"
    fig.text(0.022, 0.947, "Cancer incidence by age", size=21, weight="bold", color=ink)
    fig.text(0.022, 0.913, "Cases per 100,000 person-years", size=12, color=muted)
    fig.text(0.525, 0.400, "Age group (years)", ha="center", size=11, color=muted)
    groups = [f"{i}\u2013{i + 4}" for i in range(0, 85, 5)] + ["85+"]
    panels = [
        (grid[0, :], "", groups[1:], rates[:, 3:], eu[1:], us[2:]),
        (grid[1, 0], "Early life in Europe", groups[:5], rates[:, 2:7], eu[:5], None),
        (
            grid[1, 1],
            "Early life in the US",
            ["<1", "1\u20134", *groups[1:5]],
            rates[:, [0, 1, 3, 4, 5, 6]],
            None,
            us[:6],
        ),
        (grid[1, 2], "Late life", groups[-4:], rates[:, -4:], eu[-4:], us[-4:]),
    ]
    for i, (position, title, labels, models, european, american) in enumerate(panels):
        ax = fig.add_subplot(position)
        x = np.arange(len(labels))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4ea", lw=0.8)
        ax.spines[:].set_visible(False)
        ax.set_xticks(x, labels)
        ax.tick_params(colors=muted, length=0, pad=6, labelsize=10)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_title(title, loc="left", fontsize=13, weight="bold", color=ink, pad=10)
        for (_, _, name, color, style), values in zip(MODELS, models, strict=True):
            ax.plot(x, values, color=color, ls=style, lw=2.5, label=name)
        if european is not None:
            ax.scatter(
                x,
                european,
                s=48,
                color=ink,
                edgecolors="white",
                linewidths=1,
                zorder=4,
                label="European observations",
            )
        if american is not None:
            ax.scatter(
                x,
                american,
                s=43,
                marker="D",
                facecolors="white",
                edgecolors=ink,
                linewidths=1.5,
                zorder=3,
                label="US observations",
            )
        ax.set_xlim(-0.28, len(x) - 0.72)
        if i == 0:
            ax.set_ylim(-70, 2350)
            ax.set_yticks(range(0, 2251, 500))
            handles, names = ax.get_legend_handles_labels()
            fig.legend(
                handles[:4],
                names[:4],
                loc="upper left",
                bbox_to_anchor=(0.016, 0.897),
                ncol=4,
                frameon=False,
                fontsize=11,
                labelcolor=ink,
                columnspacing=1.75,
            )
            fig.legend(
                handles[4:],
                names[4:],
                loc="upper right",
                bbox_to_anchor=(0.972, 0.975),
                ncol=2,
                frameon=False,
                fontsize=11,
                labelcolor=ink,
                handletextpad=0.25,
            )
        elif i < 3:
            ax.set_ylim(-1, 41)
        else:
            ax.set_ylim(1750, 2300)
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


def build(root: Path) -> None:
    """Write an adjacent image link for sharing outside the project."""
    note = Path(__file__).resolve().parents[1] / "docs" / NOTE
    text = note.read_text()
    reference = f"../output/incidence-lifespan-20261214/collaborator/{FIGURE}"
    if text.count(reference) != 1:
        raise ValueError("Expected one incidence figure in the note")
    folder = root / "collaborator"
    folder.mkdir(exist_ok=True)
    draw(root, folder / FIGURE)
    (folder / NOTE).write_text(text.replace(reference, FIGURE))
    with ZipFile(folder / "incidence-note.zip", "w", ZIP_DEFLATED) as package:
        for name in (NOTE, FIGURE):
            package.write(folder / name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path("output/incidence-lifespan-20261214")
    )
    build(parser.parse_args().root)
