"""Explain changes in the simulated insulin drive on the two training fits."""

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.research import trajectory_function_fitting as tf
from scripts import report_double_peak as plot
from scripts import run_double_peak as f


def breakdown(expression, params, values):
    """Partition the typed RHS inside its zero floor, counting products once."""
    import casadi as ca

    parser = RestrictedParser()
    tree = parser.parse(expression, location="I").tree
    floors = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and node.func.id == "max"
        and any(
            isinstance(x, ast.Name) and x.id == "shapeGain3" for x in ast.walk(node)
        )
    ]
    if (
        len(floors) != 1
        or not isinstance(floors[0].args[0], ast.Constant)
        or floors[0].args[0].value != 0
    ):
        raise ValueError("Expected a zero-clipped drive")
    parsed = parser.parse(ast.unparse(floors[0].args[1]), location="drive")
    keys = sorted(parsed.symbols - params.keys())
    if not set(keys) <= values.keys():
        raise ValueError("Missing simulated signal")
    channels = {k: ca.DM(values[k]) for k in keys}

    def drive(keep):
        p = params | {f"shapeGain{i}": 0.0 for i in range(4) if i not in keep}
        return np.asarray(_translate(ca, parsed, p | channels)).ravel()

    base = drive([])
    fast = drive([0, 1]) - base
    slow = drive([2, 3]) - base
    combined = drive(range(4))
    if not np.allclose(combined, base + fast + slow, atol=1e-8, rtol=1e-10):
        raise ValueError("Terms do not separate")
    target = np.maximum(0, combined)
    insulin = values["I"]
    return {
        "base": base,
        "meal": fast,
        "glucose": slow,
        "target": target,
        "I": insulin,
        "slope": np.exp(params["auto1r"]) / np.sqrt(300.0) * (target - insulin),
    }


def traces(summary):
    """Require agreement with fine-grid training replays at every sample."""
    case = f.dp.edit(f.intake()[0], "meal3")
    m = f.setup(case)
    e = m.e
    flow = tf._Rollout(e.graph, e.formula, e.names, tf.replay_grid(e.substeps)[1])
    rows = [row for row in e.rows if row.trajectory_id in plot.DOSES]
    curves = plot.panels(summary["display"])
    eq = e.formula["equations"]["I"]
    result = {}
    for name, key in zip(("Cascade A", "Cascade B"), f.STARTS, strict=True):
        params = summary["models"]["meal3"]["modes"]["joint"]["branches"][key][
            "parameters"
        ]
        out = {}
        for row, (_, states) in zip(
            rows,
            flow.run([flow.record(r) for r in rows], e.vector(params)),
            strict=True,
        ):
            if any(row.inputs[e.spec["revision"]["driver"]]):
                raise ValueError("Expected unforced insulin")
            values = row.auxiliaries | dict(zip(flow.states, states, strict=True))
            info = breakdown(eq, params, values)
            if np.any(values["revisionZ"]) or not np.allclose(
                info["I"], curves[row.trajectory_id][name], atol=1e-7, rtol=0
            ):
                raise ValueError("Inconsistent explanation")
            out[row.trajectory_id] = {k: v.tolist() for k, v in info.items()}
        result[name] = out
    return result


def render(data, path):
    """Show both fitted drives and the sign of their instantaneous slopes."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    fig = Figure(figsize=(12.5, 8.1), facecolor="white")
    fig.text(
        0.075,
        0.94,
        "Why insulin rises twice",
        color=plot.INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.075,
        0.892,
        "The meal contribution fades before the glucose response takes over. "
        "Shading marks the measured dip.",
        fontsize=12,
        color=plot.SLATE,
    )
    palette = {
        "meal": ("#c45b21", "Meal and meal \N{MULTIPLICATION SIGN} glucose"),
        "glucose": ("#087e88", "Delayed glucose"),
        "base": ("#7a62b0", "Other terms"),
        "target": (plot.INK, "Combined target"),
    }
    lines = [
        Line2D([], [], color=c, lw=2.3, label=label) for c, label in palette.values()
    ]
    fig.legend(
        handles=lines,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.86),
        frameon=False,
        ncol=4,
        fontsize=11,
        labelcolor=plot.INK,
    )
    for col, key in enumerate(("train_001", "train_005")):
        x = 0.082 + 0.485 * col
        top = fig.add_axes([x, 0.505, 0.394, 0.24])
        bottom = fig.add_axes([x, 0.17, 0.394, 0.23])
        top.set_title(
            f"{plot.DOSES[key]} g meal",
            loc="left",
            fontsize=14,
            color=plot.INK,
            weight="bold",
            pad=10,
        )
        for ax in (top, bottom):
            plot._axes(ax)
            ax.axhline(0, color=plot.SLATE, lw=0.9)
            i, j, _ = f.dp.pair(data["observed"][key])["minutes"]
            ax.axvspan(i, j, color=plot.SHADE, zorder=-1)
            ax.set_xlabel("Minutes after meal onset", color=plot.SLATE, labelpad=7)
        top.set_xlim(0, 150)
        top.set_ylabel("Drive (pmol/L)", color=plot.SLATE)
        bottom.set_title(
            "Insulin slope near the first peak",
            loc="left",
            fontsize=12,
            weight="bold",
            color=plot.INK,
            pad=10,
        )
        bottom.set_ylabel("pmol/L per minute", color=plot.SLATE)
        bottom.set_xlim(30, 70)
        for name, style in (("Cascade A", "-"), ("Cascade B", "--")):
            r = data["terms"][name][key]
            for term, (color, _) in palette.items():
                top.plot(r[term][:151], style, color=color, lw=2)
            bottom.plot(range(30, 71), r["slope"][30:71], style, color=plot.INK, lw=2)
    fig.text(
        0.075,
        0.05,
        "Solid and dashed lines show separate starts. A negative slope means "
        "simulated insulin exceeds its current target.",
        color=plot.SLATE,
        fontsize=11,
    )
    fig.savefig(path, dpi=150)


def run(root):
    summary = f.sealed_read(root / "summary.json")
    curves = plot.panels(summary["display"])
    data = f.sealed_write(
        root / "drive-terms.json",
        {
            "source": summary["artifact_sha256"],
            "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "terms": traces(summary),
            "observed": {k: curves[k]["Observed"].tolist() for k in plot.DOSES},
        },
    )
    render(data, root / "drive.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=f.ROOT)
    run(cli.parse_args().root)
