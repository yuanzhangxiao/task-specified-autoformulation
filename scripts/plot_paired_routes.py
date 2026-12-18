"""Compare paired training responses before and after disabling one input path."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read

PANELS = {
    "Gp": ("Glucose mass", "mg/kg"),
    "I": ("Plasma insulin", "pmol/L"),
    "U": ("Glucose disposal", "mg/kg/min"),
}
SERIES = {
    "observed": ("Observed", "#142f4a", "-", 2.6),
    "protected": ("Protected fit", "#008477", "--", 2.0),
    "blocked": ("Path removed", "#c45621", (0, (6, 2, 1, 2)), 2.4),
    "blocked_refit": ("Path removed + insulin refit", "#624fb0", ":", 2.3),
}


SHRINK = {
    "observed": SERIES["observed"],
    "protected": SERIES["protected"],
    "partial": ("Reduced path + constrained refit", "#b84b15", ":", 2.7),
}


def read_signals(source: Path, *, shrink: bool = False) -> dict[str, np.ndarray]:
    """Require the preset two-start study's complete, synchronized training panel."""
    series = SHRINK if shrink else SERIES
    record = sealed_read(source)
    if (
        record.get("training_only") is not True
        or record.get("diagnostic_only") is not True
    ):
        raise ValueError("Expected training-only diagnostic")
    try:
        sample = record["results"]["p00-both/0"]
        identity = sample["pair"]
        if (
            identity["on"],
            identity["off"],
            identity["target"],
            identity["peak_time"],
        ) != ("train_015", "train_003", "I", 44):
            raise ValueError("Unexpected training pair")
        if shrink and (
            sample["partial"]["losses"] or not sample["partial"]["solver"]["success"]
        ):
            raise ValueError("Unresolved constrained trial")
        signals = sample["signals"]
        time = np.asarray(signals["time"])
        result = {
            target: np.array([signals[name][target] for name in series], dtype=float)
            for target in PANELS
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Missing or invalid paired response") from exc
    if not np.array_equal(time, np.arange(301)) or any(
        y.shape != (len(series), 301) or not np.isfinite(y).all()
        for y in result.values()
    ):
        raise ValueError("Expected 301 aligned finite differences")
    return result


def render(source: Path, out: Path, *, shrink: bool = False) -> None:
    """Plot the recorded deltas in physical units on a common time interval."""
    import matplotlib.pyplot as plt

    data = read_signals(source, shrink=shrink)
    series = SHRINK if shrink else SERIES
    short_names = (
        ("Observed", "Protected", "Reduced")
        if shrink
        else ("Observed", "Protected", "Removed", "Refitted")
    )
    filename = "shrink" if shrink else "routes"
    ink, muted = "#142f4a", "#4b6376"
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.6))
    fig.subplots_adjust(left=0.059, right=0.98, bottom=0.368, top=0.715, wspace=0.31)
    fig.text(
        0.026,
        0.913,
        "Reducing the direct insulin input to the glucose equation"
        if shrink
        else "Removing the direct insulin input to the glucose equation",
        color=ink,
        size=19,
        weight="bold",
    )
    fig.text(
        0.026,
        0.849,
        "T2-easy training    •    train_015 \u2212 train_003    •    "
        "p00, start 0    •    "
        "Only train_015 includes administered insulin",
        color=muted,
        size=11,
    )
    for ax, (key, (name, units)) in zip(axes, PANELS.items(), strict=True):
        ax.set_title(name, loc="left", size=12, pad=11, weight="bold", color=ink)
        ax.set_xlim(30, 90)
        ax.set_xticks([30, 44, 60, 75, 90])
        ax.set_xlabel("Time (min)", color=muted)
        ax.set_ylabel(f"Change ({units})", color=muted)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a6b6c6")
        ax.tick_params(length=0, pad=6, labelsize=9.5, colors=muted)
        ax.grid(axis="y", color="#dce5eb")
        ax.axhline(0, color="#8fa5b7", lw=0.9)
        for t in (44, 60):
            ax.axvline(t, color="#b3c2d0", lw=0.9)
        for (label, color, style, width), trace in zip(
            series.values(), data[key], strict=True
        ):
            ax.plot(
                np.arange(30, 91),
                trace[30:91],
                label=label,
                c=color,
                lw=width,
                ls=style,
            )
        ax.margins(y=0.09)
        pos = ax.get_position()
        for j, t in enumerate((44, 60)):
            x = pos.x0 + pos.width * (0.69 + 0.305 * j)
            fig.text(x, 0.242, f"{t} min", ha="right", color=muted, size=10)
            for i, (_, color, _, _) in enumerate(series.values()):
                y = 0.202 - 0.037 * i
                if j == 0:
                    short = short_names[i]
                    fig.text(pos.x0, y, short, color=color, size=10)
                value = f"{data[key][i, t]:+.3f}".replace("-", "\u2212")
                fig.text(x, y, value, ha="right", color=color, size=10, weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(0.018, 0.801),
        handlelength=3,
        fontsize=10.5,
    )
    fig.text(
        0.026,
        0.032,
        "The fit reduces one glucose gain and adjusts three insulin parameters. "
        "The disposal rise remains too large."
        if shrink
        else "The first removal keeps every other coefficient fixed. "
        "The refit adjusts only the two insulin gains and the filter rate.",
        color=muted,
        size=10,
    )
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(out / f"{filename}.png", dpi=145)
    fig.savefig(out / f"{filename}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    render(args.source, args.out)
    render(args.source, args.out, shrink=True)
