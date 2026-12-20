"""Post-score verification using a separate implementation of the four equations."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean, median, pvariance

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash

from . import fixture

NAMES = ("default", "intervals")


def independent(event: dict, substeps: int) -> list[float]:
    """Fixed-step RK4 from the exported schedule, ignoring the generator's knots."""
    if type(substeps) is not int or substeps <= 0:
        raise ValueError("Positive substep count required")

    def derivative(z, u):
        m, a, b, y = z
        return np.array(
            [0.62 * (u - m), 0.24 * m + 0.14 * u - a - math.tanh(15 * y), a - b, b - y]
        )

    t = event["time"]
    u = event["inputs"]["control"]
    z = np.array([0.0, 0.37, -0.21, event["initial"]["reading"]])
    series = [float(z[-1])]
    for i, dt in enumerate(np.diff(t)):
        h = dt / substeps
        du = (u[i + 1] - u[i]) / substeps
        for j in range(substeps):
            v = u[i] + j * du
            a = derivative(z, v)
            b = derivative(z + 0.5 * h * a, v + 0.5 * du)
            c = derivative(z + 0.5 * h * b, v + 0.5 * du)
            d = derivative(z + h * c, v + du)
            z = z + h * (a + 2 * b + 2 * c + d) / 6
        series.append(float(z[-1]))
    return series


def verify(root: Path):
    """Require the completed paired score before independently reconstructing truth."""
    work = root / "evaluation"
    score = sealed_read(work / "scores.json")
    plan = sealed_read(work / "plan.json")
    manifest, rows, requests = fixture.check(root)
    if (
        score["plan"] != plan["artifact_sha256"]
        or plan["config"]["manifest"] != manifest["artifact_sha256"]
    ):
        raise ValueError("Unrelated scores or inputs")
    answers = [sealed_read(work / f"answer-{i}.json") for i in range(len(requests))]
    if content_hash([x["value"] for x in answers]) != score["answers"]:
        raise ValueError("Different answer ledger")
    for i, r in enumerate(answers):
        if r["plan"] != content_hash([score["plan"], i, requests[i]]):
            raise ValueError("Changed reference or request")
    variance = pvariance(v for r in rows for v in r["targets"]["reading"])
    submissions = plan["config"]["submissions"]
    curves = []
    gaps = []
    scores = []
    for i, q in enumerate(requests):
        y = answers[i]["value"]["reference"]
        independently = independent(q, 64)
        gaps.append(max(abs(u - v) for u, v in zip(y, independently, strict=True)))
        entry = {"reference": y}
        for arm in NAMES:
            pred = submissions[arm]["records"][i]
            if pred["status"] != "forecast":
                raise ValueError("Full-coverage plot requires every issued trajectory")
            f = pred["curve"]

            def loss(actual, forecast=f):
                return (
                    fmean(
                        (a - b) ** 2
                        for a, b in zip(actual[1:], forecast[1:], strict=True)
                    )
                    / variance
                )

            scores.append(abs(loss(y) - score[arm]["records"][i]["nmse"]))
            entry[arm] = f
        curves.append(entry)
    if max(gaps) > 1.0e-8 or max(scores) > 1.0e-12:
        raise ValueError("Independent verification failed")
    for arm in NAMES:
        vals = [r["nmse"] for r in score[arm]["records"]]
        if [fmean(vals), median(vals), max(vals)] != [
            score[arm][k] for k in ("mean", "median_scored", "worst_scored")
        ]:
            raise ValueError("Aggregate mismatch")
    audit = sealed_write(
        work / "audit.json",
        {
            "scores": score["artifact_sha256"],
            "max_rk4_gap": max(gaps),
            "max_nmse_error": max(scores),
            "verified": len(scores),
        },
    )
    return audit, score, requests, curves


def plot(root: Path):
    """Show all requests, their driving signals and both issued curves."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    audit, score, requests, curves = verify(root)
    colors = ["#162d44", "#0a7b78", "#c04b25"]
    labels = ["Reference", "Whole-event rule", "Interval rule"]
    styles = ["-", "--", ":"]
    with plt.rc_context(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "text.color": colors[0],
            "ytick.color": "#435568",
            "xtick.color": "#435568",
        }
    ):
        fig = plt.figure(figsize=(12.5, 9.3))
        fig.text(
            0.05,
            0.936,
            "How the two feedback models respond to new commands",
            fontsize=18,
            weight="bold",
        )
        fig.text(
            0.05,
            0.89,
            f"Four new schedules    /    Mean NMSE   {score['default']['mean']:.3f}"
            f"  whole event   ·   {score['intervals']['mean']:.3f}  interval"
            "    /    Lower is better",
            fontsize=11,
        )
        keys = [
            Line2D([], [], lw=2.6, ls=s, color=c, label=label)
            for s, c, label in zip(styles, colors, labels, strict=True)
        ]
        fig.legend(
            handles=keys,
            ncol=3,
            loc="upper left",
            frameon=False,
            bbox_to_anchor=(0.04, 0.879),
        )
        bottom, top = (
            f(np.concatenate([line for entry in curves for line in entry.values()]))
            for f in (min, max)
        )
        for i, (q, entry) in enumerate(zip(requests, curves, strict=True)):
            x = 0.083 + 0.472 * (i % 2)
            y = 0.511 - 0.384 * (i // 2)
            ax = fig.add_axes([x, y, 0.393, 0.198])
            up = fig.add_axes([x, y + 0.215, 0.393, 0.052])
            t = q["time"]
            u = q["inputs"]["control"]
            up.fill_between(t, u, 0, color="#aabcce", alpha=0.50)
            up.plot(t, u, color="#5e778c", lw=1.25)
            up.axhline(0, color="#91a3b5", lw=0.45)
            up.set(
                xlim=(0, t[-1]),
                ylim=(-1.1, 1.1),
                xticks=[],
                yticks=[-1, 1],
                ylabel="Input",
            )
            up.set_title(f"Request {i + 1}", loc="left", weight="bold", fontsize=12)
            nmse = [score[k]["records"][i]["nmse"] for k in NAMES]
            up.set_title(
                f"NMSE    {nmse[0]:.3f}  /  {nmse[1]:.3f}", loc="right", fontsize=10.5
            )
            for j, k in enumerate(("reference", *NAMES)):
                ax.plot(
                    t,
                    entry[k],
                    lw=2.4 if j == 2 else 1.9,
                    color=colors[j],
                    ls=styles[j],
                )
            ax.set(
                xlim=(0, t[-1]),
                ylim=(bottom - 0.014, top + 0.014),
                ylabel="Output",
                xticks=[0, 5, 10, 15, 20],
            )
            ax.grid(axis="y", color="#d3dce4", lw=0.6)
            if i >= 2:
                ax.set_xlabel("Time")
            for p in [up, ax]:
                p.tick_params(length=0, labelsize=9)
        fig.text(
            0.05,
            0.035,
            "Gray strips show the input. Each response starts at its measured value."
            " The two NMSEs follow the legend order and exclude time zero.",
            fontsize=10,
            color="#425772",
        )
        fig.savefig(
            root / "comparison.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        fig.savefig(root / "comparison.png", dpi=144)
        plt.close(fig)
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    print(plot(cli.parse_args().root))
