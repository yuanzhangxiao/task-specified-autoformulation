"""Render figures from the locked forecast and assessment reports, without refitting."""

from __future__ import annotations

import argparse
import csv
import json
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

INK = "#182635"
MUTED = "#485A6B"
GRID = "#D6DDE3"
BLUE = "#00689D"
FIRE = "#BE4B14"
TINT = "#E4F1F5"
WIDTH = 6.74
PULSE = "c1f6a495972b39006fce14cd"


def read(path: Path) -> list[dict[str, str]]:
    """Read a sealed CSV extract without inferring types."""
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def values(rows: list[dict[str, str]], key: str) -> np.ndarray:
    """Extract a finite vector or stop the build."""
    vector = np.asarray([float(row[key]) for row in rows])
    if not np.isfinite(vector).all() or not len(vector):
        raise ValueError(f"Missing or non-finite {key}")
    return vector


def settings() -> None:
    """Make all lettering readable at the actual ICML print width."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica"],
            "text.usetex": True,
            "font.size": 8.1,
            "axes.labelsize": 8.2,
            "axes.labelpad": 3.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.5,
            "axes.edgecolor": MUTED,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "path.simplify": False,
        }
    )


def title(ax: Axes, text: str) -> None:
    """Align each title at its panel's left edge."""
    label = r"\textbf{" + text.replace("   ", r"\enspace ") + "}"
    ax.set_title(label, loc="left", fontsize=8.7, pad=6.2)


def grid(ax: Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.45)


def save(fig: Figure, destination: Path) -> None:
    fig.savefig(
        destination,
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"},
    )
    plt.close(fig)


def pathway(ax: Axes, y: float, nodes: list[str], color: str) -> None:
    """Show only paths from the queried input."""
    xx = np.linspace(0.12, 0.85, len(nodes))
    for x, end in pairwise(xx):
        ax.annotate(
            "",
            (end - 0.096, y),
            (x + 0.096, y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 1.2,
                "mutation_scale": 8.2,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
    for x, text in zip(xx, nodes, strict=True):
        ax.add_patch(Circle((x, y), 0.095, facecolor="white", edgecolor=color, lw=1.05))
        ax.text(x, y, text, ha="center", va="center", fontsize=9)


def pulse(report: Path, dest: Path) -> None:
    """The displayed contrast is one example, selected after scoring."""
    raw = (
        report.read_text(encoding="utf-8")
        .split('id="data">', 1)[1]
        .split("</script>", 1)[0]
    )
    case = next(c for c in json.loads(raw)["cases"] if c["id"] == PULSE)
    p = case["pairs"][0]
    t = np.asarray(case["clock"])
    u = np.asarray(p["input"])
    obs, current, history = (
        np.asarray(v) for v in [p["observed"], p["c"][0], p["h"][0]]
    )
    assert len(t) == 29 and np.array_equal(np.flatnonzero(u), np.arange(4, 12))
    np.testing.assert_allclose(
        [obs[12], current[12], history[12]], [-0.3225, 0, -0.4613096], atol=1e-6
    )
    fig = plt.figure(figsize=(WIDTH, 2.14))
    diagram = fig.add_axes([0.005, 0.19, 0.205, 0.65], aspect="equal")
    driver = fig.add_axes([0.297, 0.235, 0.220, 0.61])
    resp = fig.add_axes([0.626, 0.235, 0.36, 0.61])
    diagram.set_axis_off()
    title(diagram, "A   Queried paths")
    diagram.text(0.02, 0.908, r"\textbf{Current input}", color=FIRE)
    pathway(diagram, 0.72, [r"$u_1$", r"$y$"], FIRE)
    diagram.text(0.02, 0.42, r"\textbf{With memory}", color=BLUE)
    pathway(diagram, 0.23, [r"$u_1$", r"$z$", r"$y$"], BLUE)
    for ax in (driver, resp):
        grid(ax)
        ax.set(xlim=(0, 1), xticks=[0, 0.5, 1], xlabel="Time")
        ax.axvspan(t[4], t[12], color=TINT, lw=0, zorder=0)
        ax.axvline(t[12], color=MUTED, lw=0.82, dashes=(2, 2))
    title(driver, "B   Input pulse")
    driver.set(
        ylabel=r"Input difference  $\Delta u_1$", ylim=(-0.09, 1.18), yticks=[0, 0.5, 1]
    )
    driver.step(t, u, where="post", color=INK, lw=1.6)
    driver.text(
        0.486, 0.825, "Inputs\nagree\nagain", fontsize=7.7, va="top", color=MUTED
    )
    title(resp, "C   Output after the return")
    resp.set(
        ylabel=r"Output difference  $\Delta y$",
        ylim=(-0.67, 0.345),
        yticks=[-0.6, -0.3, 0, 0.3],
    )
    resp.step(t, current, where="post", lw=1.35, color=FIRE, dashes=(4, 2))
    resp.plot(t, history, color=BLUE, lw=1.52)
    resp.scatter(
        t[1:], obs[1:], s=10.5, color=INK, edgecolor="white", linewidth=0.35, zorder=3
    )
    resp.annotate(
        "Pulse ends",
        (t[12], 0.016),
        (0.53, 0.22),
        fontsize=7.7,
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": MUTED},
        color=MUTED,
    )
    save(fig, dest / "pulse.pdf")


def legend(fig: Figure, y: float) -> None:
    """Use distinct dash patterns so the curves survive grayscale printing."""
    handles = [
        Line2D([], [], color=INK, lw=1.45, label="Observed"),
        Line2D([], [], color=FIRE, lw=1.26, dashes=(4.1, 1.8), label="Easy forecast"),
        Line2D([], [], color=BLUE, lw=1.4, dashes=(1.2, 1.05), label="Hard forecast"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, y),
        ncol=3,
        handlelength=3.1,
        handletextpad=0.6,
        borderaxespad=0,
        borderpad=0,
        columnspacing=2.6,
    )


def lines(
    ax: Axes, t: np.ndarray, obs: np.ndarray, easy: np.ndarray, hard: np.ndarray
) -> None:
    grid(ax)
    ax.plot(t, obs, color=INK, lw=1.5)
    ax.plot(t, easy, color=FIRE, lw=1.3, dashes=(4.1, 1.8))
    ax.plot(t, hard, color=BLUE, lw=1.45, dashes=(1.2, 1.05))


def insulin(packet: Path, dest: Path) -> None:
    """Only the infusion comparison uses a training control."""
    fig = plt.figure(figsize=(WIDTH, 2.40))
    for i, stem in enumerate(["infusion", "meal"]):
        ax = fig.add_axes([0.102 + 0.486 * i, 0.288, 0.395, 0.59])
        rows = read(packet / f"{stem}.csv")
        easy, hard = (
            [r for r in rows if f"named_{a}" in r["variant"]] for a in ("easy", "hard")
        )
        t = values(easy, "time")
        obs = values(easy, "observed")
        np.testing.assert_array_equal(t, values(hard, "time"))
        np.testing.assert_allclose(obs, values(hard, "observed"))
        ep, hp = (values(f, "predicted") for f in (easy, hard))
        lines(ax, t, obs, ep, hp)
        ax.set(xlim=(0, 300), xticks=[0, 60, 120, 180, 240, 300], xlabel="Time (min)")
        if i == 0:
            title(ax, "A   Effect of an infusion")
            ax.set(
                ylim=(-19, 31),
                yticks=[-15, 0, 15, 30],
                ylabel=r"$\Delta$ insulin (pmol/L)",
            )
            ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
            np.testing.assert_allclose(
                [obs[37], ep[37], hp[37]], [25.55, -0.19, 25.24], atol=0.006
            )
            ax.axvline(37, color=MUTED, lw=0.6, dashes=(2, 2), zorder=1)
            ax.annotate(
                "Minute 37",
                (37, 25.55),
                (98, 23.35),
                fontsize=7.5,
                arrowprops={"arrowstyle": "->", "lw": 0.7, "color": MUTED},
                color=MUTED,
            )
        else:
            title(ax, "B   Insulin after a 180 g meal")
            ax.set(
                ylim=(-20, 822),
                yticks=[0, 200, 400, 600, 800],
                ylabel="Insulin (pmol/L)",
            )
            assert int(obs.argmax()) == 93
    legend(fig, 0.018)
    save(fig, dest / "insulin.pdf")


def frequency(packet: Path, dest: Path) -> None:
    """Use common ordinate limits, including on the training reference."""
    rows = read(packet / "device-traces.csv")
    scores = {
        r["protocol"]: float(r["nmse"]) for r in read(packet / "device-scores.csv")
    }
    fig = plt.figure(figsize=(WIDTH, 2.90))
    protocols = [
        ("train_sine_p8", "A   Training, period 8"),
        ("test_fast_frequency", "B   Test, period 5"),
        ("test_unseen_chirp", "C   Test, frequency sweep"),
    ]
    for i, (protocol, label) in enumerate(protocols):
        one = [r for r in rows if r["protocol"] == protocol]
        t = values(one, "time")
        assert len(t) == 601 and np.isclose(t[-1], 60)
        x = 0.082 + 0.311 * i
        drive = fig.add_axes([x, 0.688, 0.282, 0.197])
        resp = fig.add_axes([x, 0.251, 0.282, 0.398])
        title(drive, label)
        drive.plot(t, values(one, "input"), lw=0.8, color=MUTED)
        lines(resp, t, *(values(one, k) for k in ("observed", "easy", "hard")))
        drive.set(ylim=(-1.05, 1.05), yticks=[-1, 0, 1], xticks=[], xlim=(0, 60))
        resp.set(
            ylim=(-11.5, 5.5),
            yticks=[-10, -5, 0, 5],
            xticks=[0, 20, 40, 60],
            xlim=(0, 60),
            xlabel="Time",
        )
        if i:
            for ax in [drive, resp]:
                ax.tick_params(axis="y", labelleft=False)
        else:
            drive.set_ylabel("Input")
            resp.set_ylabel("Output")
        resp.text(
            0.5,
            -0.468,
            f"Hard NMSE  {scores[protocol]:.3f}",
            transform=resp.transAxes,
            ha="center",
            fontsize=7.85,
            color=BLUE,
        )
    legend(fig, 0.009)
    save(fig, dest / "frequency.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path, help="Frozen paper packet")
    parser.add_argument(
        "assessment", type=Path, help="Constructed assessment REPORT.html"
    )
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    settings()
    pulse(args.assessment, args.destination)
    insulin(args.packet, args.destination)
    frequency(args.packet, args.destination)


if __name__ == "__main__":
    main()
