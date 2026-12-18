"""Plot latent quantities and incidence for the four-parameter conversion model."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter

from scripts import deg_hybrid_check as check

TAG = "linear-baseShare-spread"
DARK = "#18293b"
GREY = "#45596b"
GREEN = "#007565"
BLUE = "#2466a1"
PLUM = "#804686"


def draw() -> plt.Figure:
    """Show simulated cellular and lesion states separately from observations."""
    row = check.forecasts()[TAG]
    cases, years = check.fit.incidence.read_counts(check.fit.incidence.COUNTS)
    obs = cases / years * 1e5
    age = np.arange(101)
    mid = np.r_[np.arange(27.5, 85, 5), 90]
    fig = plt.figure(figsize=(10.1, 9.35), facecolor="white")
    fig.text(
        0.047,
        0.956,
        "Why diagnoses can fall as mutant cells expand",
        color=DARK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.049,
        0.919,
        "European incidence  /  Linear lesion emergence, "
        "conversion linked to the share of mutants with ≥2 drivers",
        color=GREY,
        fontsize=11,
    )
    axes = []
    for bottom, height, heading in [
        (
            0.696,
            0.15,
            "A    Cells carrying at least one driver   ·   modelled fraction",
        ),
        (0.458, 0.15, "B    Unconverted lesions   ·   modelled number per person"),
        (0.139, 0.215, "C    New diagnoses   ·   cases per 100,000 person-years"),
    ]:
        ax = fig.add_axes([0.102, bottom, 0.704, height])
        axes.append(ax)
        ax.text(
            0,
            1.12,
            heading,
            transform=ax.transAxes,
            fontsize=12,
            weight="bold",
            color=DARK,
            va="bottom",
        )
        ax.set_xlim(25, 95)
        ax.set_xticks(np.arange(25, 96, 10))
        ax.grid(axis="y", color="#d9e1e8", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=10, colors=GREY)
        ax.axvspan(85, 95, color="#fff2de", zorder=-1)
        ax.axvline(85, color="#cc9651", lw=1.1, ls=(0, (3, 3)))
        if len(axes) < 3:
            ax.tick_params(labelbottom=False)
    a, b, c = axes
    for ax, key, color, limits, ticks, fmt in [
        (a, "mutant", GREEN, (0, 1.03), [0, 0.25, 0.5, 0.75, 1], "{x:.0%}"),
        (b, "stock", PLUM, (0, 0.24), [0, 0.05, 0.1, 0.15, 0.2], "{x:.2f}"),
    ]:
        x = np.array(row[key])
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(StrMethodFormatter(fmt))
        ax.plot(age, x, color=color, lw=2.8)
        ax.plot([80, 90], x[[80, 90]], "o", color=color, mec="white", ms=7)
        ax.text(
            1.027, 0.66, "Ages 80 → 90", color=GREY, transform=ax.transAxes, fontsize=10
        )
        label = "  →  ".join(
            format(v, ".0%" if key == "mutant" else ".3f") for v in x[[80, 90]]
        )
        ax.text(
            1.027,
            0.44,
            label,
            transform=ax.transAxes,
            fontsize=12,
            color=color,
            weight="bold",
        )
    c.set_ylim(0, 2300)
    c.set_yticks([0, 500, 1000, 1500, 2000])
    c.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    r = np.array(row["europe"])
    c.plot(mid, r, color=BLUE, lw=2.6)
    c.scatter(mid, obs, color=DARK, edgecolor="white", linewidth=1.1, s=41, zorder=5)
    c.scatter(mid[-1], r[-1], facecolor="white", edgecolor=BLUE, lw=2, s=39, zorder=4)
    c.set_xlabel("Age in years", color=GREY, fontsize=11, labelpad=8)
    c.text(
        1.027,
        0.84,
        "85+ group",
        transform=c.transAxes,
        fontsize=11,
        weight="bold",
        color=DARK,
    )
    for y, txt, value, color, fill in [
        (0.69, "Model", r[-1], BLUE, "white"),
        (0.38, "Observed", obs[-1], DARK, DARK),
    ]:
        c.plot(
            [1.035],
            [y + 0.021],
            marker="o",
            mfc=fill,
            mec=color,
            mew=1.5,
            ms=5.3,
            transform=c.transAxes,
            clip_on=False,
        )
        c.text(1.055, y, txt, color=color, fontsize=10, transform=c.transAxes)
        c.text(
            1.027,
            y - 0.125,
            f"{value:,.0f}",
            color=color,
            weight="bold",
            fontsize=13,
            transform=c.transAxes,
        )
    fig.text(
        0.048,
        0.045,
        "Only the dark points are registry observations. "
        "The line in C connects predicted age-group averages.",
        color=GREY,
        fontsize=10,
    )
    fig.text(
        0.048,
        0.022,
        "Shading marks ages outside the fit. We approximate 85+ with ages "
        "85 to 94. Data from 15 CI5plus registries, 2008 to 2017.",
        color=GREY,
        fontsize=10,
    )
    return fig


def main() -> None:
    """Write a screen view and a vector copy of the same scientific figure."""
    folder = check.af.ROOT / "figure"
    folder.mkdir(exist_ok=True, parents=True)
    fig = draw()
    fig.savefig(folder / "conversion.png", dpi=160)
    fig.savefig(
        folder / "conversion.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
