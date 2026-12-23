"""Check and draw three *training* examples from saved ablations. No refits."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from figures import (
    BLUE,
    FIRE,
    INK,
    MUTED,
    TINT,
    WIDTH,
    grid,
    plt,
    save,
    settings,
    title,
)
from matplotlib.axes import Axes
from matplotlib.patches import Ellipse
from scipy.special import j0, j1

# Identifiers from the frozen requests, used only to reproduce manuscript examples.
T1 = "3d99262a8abe7bd5da4b549bff1223daf601342919bf9d59606afdaccb70f71f"
PEAK = "178aabc0021713bf9795113223e4c657a882e3da1f0857523e7f47ef30926a84"
PAIR = "3a6e7e7473c5e95011982f7e54c79a11d9c628c3d3564a1e5a6f8c8b424febbe"


def replay(root: Path, requests: list[dict], forecasts: np.ndarray) -> None:
    """Independently evaluate the displayed T1 equations at unrounded coefficients."""
    with ZipFile(root / "method/MODELS.zip") as z:
        fit = json.loads(z.read(T1 + "/selection.json"))["primary"]
    p = fit["model"]["point"]
    rho, rate = (p[12], np.exp(-p[13])) if len(p) == 16 else (0, 0)
    names = ["EGP", "Uii", "E", "Gt"]
    series = [r["schedule"] for r in requests]
    v = np.array(
        [
            [row["auxiliaries"][j] for j in names]
            + [row["inputs"]["meal_rate_g_per_min"]]
            for row in series
        ]
    ).transpose(2, 1, 0)
    v -= np.array([1.9157859800902348, 1.0, 0.0, 130.4067232407926, 0.0])[None, :, None]
    assert np.flatnonzero(v[:, 4, 8] != v[:, 4, 2])[0] == 91
    np.testing.assert_array_equal(
        np.any(v[:, :, 8] != v[:, :, 2], axis=0), [1, 0, 0, 1, 1]
    )
    assert len(p) in (14, 16) and fit["parts"] == 4

    def field(state: np.ndarray, signals: np.ndarray) -> np.ndarray:
        glucose, z, memory = state
        a, _, _, b, u = signals
        x = np.tanh((z + 0.10051297307509073) / 19.814506465934027)
        q = np.tanh((z + 0.10051297307509073) / 19.8682542253629)
        y = np.tanh(b / 230.0698557588445)
        first = p[-2] * j1(-1.5 * y + 3 * x * y)
        zero = p[-1] * (j0(-0.75 * q**2 - 0.375 * y**2) - 1)
        return np.array(
            [
                p[0]
                - np.exp(p[10]) * (glucose - 172.58334024789002)
                + np.asarray(p[1:6]) @ signals
                + z
                + p[9] * a * b
                + zero,
                p[7] * a - np.exp(p[11]) * z + p[8] * b + first + rho * memory,
                rate * (u / 30 - memory),
            ]
        )

    g0 = np.array([row["initial"]["Gp"] for row in series])
    state = np.stack([g0, 0 * g0 + p[6], 0 * g0])
    trace = [g0]
    dt = 0.25
    for left, right in itertools.pairwise(v):
        dv = dt * (right - left)
        for part in range(4):
            a = left + part * dv
            mid = a + 0.5 * dv
            k1 = field(state, a)
            k2 = field(state + 0.5 * dt * k1, mid)
            k3 = field(state + 0.5 * dt * k2, mid)
            k4 = field(state + dt * k3, a + dv)
            state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        trace.append(state[0])
    simulated = np.array(trace).T
    np.testing.assert_allclose(simulated, forecasts, atol=1e-10, rtol=0)
    print(
        root.name,
        "T1 max absolute replay discrepancy",
        np.max(abs(simulated - forecasts)),
    )


def examples(root: Path) -> list[np.ndarray]:
    """Join by fixed task and event order and check the numerical claims in the text."""
    records = root / "frozen/train"
    answers = json.loads((records / "outcomes.json").read_text())["answers"]
    cases = json.loads((records / "requests.json").read_text())["batch"]
    outputs = {
        policy: json.loads(
            (root / policy / "train/issued/predictions.json").read_text()
        )["predictions"]
        for policy in ["no_route", "frozen", "unprotected"]
    }
    panels = []
    for key, signal, channel, alternative, indices in [
        (T1, "Gp", "channel000001", "no_route", [8, 2]),
        (PEAK, "I", "channel000002", "unprotected", [10]),
        (PAIR, "I", "channel000002", "unprotected", [15, 3]),
    ]:
        for i, (r, y) in enumerate(zip(cases[key], answers[key], strict=True)):
            assert y["event"] == f"train_{i:03d}" and r["slot"] == y["slot"]
            np.testing.assert_array_equal(r["schedule"]["time"], np.arange(301))
        values = [np.array([r["targets"][signal] for r in answers[key]])]
        for policy in ["frozen", alternative]:
            pred = outputs[policy][key]
            assert [r["design"] for r in pred] == [
                r["design"] for r in outputs["frozen"][key]
            ]
            y = np.array([r["predicted"][channel] for r in pred])
            if key == T1:
                replay(root / policy, cases[key], y)
            values.append(y)
        all_y = np.stack(values)
        assert all_y.shape == (3, 16, 301) and np.isfinite(all_y).all()
        panels.append(
            all_y[:, indices[0]]
            if len(indices) == 1
            else all_y[:, indices[0]] - all_y[:, indices[1]]
        )
    glucose, peaks, contrast = panels
    np.testing.assert_array_equal(glucose.argmax(axis=1), [131, 115, 115])
    np.testing.assert_allclose(glucose[:, 131], [42.46, 34.60, 33.47], atol=0.005)
    rmse = np.mean((glucose[1:, 91:] - glucose[0, 91:]) ** 2, axis=1) ** 0.5
    np.testing.assert_allclose(rmse, [3.169, 3.216], atol=0.0005)
    np.testing.assert_array_equal(peaks.argmax(axis=1), [151, 150, 202])
    np.testing.assert_allclose(contrast[:, 44], [15.19, 1.69, 15.17], atol=0.005)
    return panels


def diagram(ax: Axes) -> None:
    """Draw only the paths from meal rate, distinguishing retained and new edges."""
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    title(ax, "A   The added route in T1")
    for start, end, color in [
        ((0.225, 0.71), (0.775, 0.71), INK),
        ((0.16, 0.56), (0.16, 0.33), BLUE),
        ((0.225, 0.19), (0.775, 0.19), BLUE),
        ((0.84, 0.33), (0.84, 0.56), INK),
    ]:
        ax.annotate(
            "",
            end,
            start,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 1.25,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 9.6,
            },
        )
    for x, y, name in [
        (0.16, 0.71, "$u$"),
        (0.84, 0.71, "$G$"),
        (0.16, 0.19, "$h_m$"),
        (0.84, 0.19, "$z$"),
    ]:
        new = name == "$h_m$"
        color = BLUE if new else INK
        ax.add_patch(
            Ellipse(
                (x, y),
                0.128,
                0.267,
                edgecolor=color,
                linewidth=1.0,
                facecolor=TINT if new else "white",
            )
        )
        ax.text(x, y, name, ha="center", va="center", color=color, fontsize=10)
    ax.text(0.50, 0.79, "Direct term retained", ha="center", color=INK)
    ax.text(0.50, 0.27, "New filtered input", ha="center", color=BLUE)
    ax.text(0.50, 0.045, r"$+0.471h_m$ in $\dot z$", ha="center", color=BLUE)


def render(panels: list[np.ndarray], dest: Path) -> None:
    """Give plots the same line styles and mark the global peaks explicitly."""
    fig = plt.figure(figsize=(WIDTH, 4.35))
    diagram(fig.add_axes([0.037, 0.61, 0.42, 0.315]))
    axes = [
        fig.add_axes([x, y, 0.39, 0.305])
        for x, y in [(0.592, 0.62), (0.095, 0.155), (0.592, 0.155)]
    ]
    records = [
        (
            "B   Second meal in T1",
            (90, 180),
            [90, 120, 150, 180],
            (-1, 48),
            [0, 20, 40],
            r"$\Delta G$ (mg/kg)",
        ),
        (
            "C   Peak timing in T2-hard",
            (135, 225),
            [135, 150, 175, 200, 225],
            (180, 240),
            [180, 200, 220, 240],
            r"$I$ (pmol/L)",
        ),
        (
            "D   Infusion response in T2-easy",
            (10, 110),
            [10, 30, 50, 70, 90, 110],
            (-4, 18),
            [-3, 0, 5, 10, 15],
            r"$\Delta I$ (pmol/L)",
        ),
    ]
    for i, (ax, series, labels) in enumerate(zip(axes, panels, records, strict=True)):
        name, span, xticks, ylim, yticks, ylabel = labels
        grid(ax)
        ax.set(
            xlim=span,
            xticks=xticks,
            ylim=ylim,
            yticks=yticks,
            ylabel=ylabel,
            xlabel="Time (min)",
        )
        title(ax, name)
        if i != 1:
            ax.axvline([131, 0, 44][i], lw=0.85, color=MUTED, dashes=(2, 2))
        for j, (color, style, marker) in enumerate(
            [
                (INK, "-", "o"),
                (BLUE, (0, (1.3, 1.0)), "s"),
                (FIRE, (0, (4.5, 1.8)), "^"),
            ]
        ):
            t = np.arange(series.shape[1])
            peak = int(series[j].argmax()) if i == 1 else (131 if i == 0 else 44)
            ax.plot(t, series[j], lw=1.32, color=color, linestyle=style)
            ax.scatter(
                peak,
                series[j, peak],
                marker=marker,
                s=18,
                edgecolors="white",
                linewidths=0.42,
                color=color,
                zorder=5,
            )
    fig.legend(
        axes[-1].lines[-3:],
        ["Observation", "Frozen", "Without route (B) or protection (C, D)"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncol=3,
        handlelength=3.3,
        handletextpad=0.6,
        borderaxespad=0,
        borderpad=0,
        columnspacing=2.4,
    )
    save(fig, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    settings()
    render(examples(args.evaluation), args.destination / "training.pdf")


if __name__ == "__main__":
    main()
