"""Show the fitted latent equations, full forecast trajectories and feature checks."""

from __future__ import annotations

import argparse
import os
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.audit_public_cstr_discovery import format_equation
from scripts.report_bounded_rehearsal import STYLE
from scripts.report_t2_meal_revision_policy import _table
from scripts.run_public_latent_discovery import OUTPUT


def latent_equations(model: dict) -> str:
    """Write the executable model with shared initial conditions and centers."""
    y = model["target"]
    target = f"({y} - {model['target_center']:.8g})"
    u = {
        s: f"({s} - {c:.8g})"
        for s, c in zip(model["names"], model["input_centers"], strict=True)
    }
    rhs = f"{model['offset']:.8g} - {model['rates'][0]:.8g} {target}"
    for s, gain in zip(model["names"], model["direct_gains"], strict=True):
        rhs += f" {gain:+.8g} {u[s]}"
    for i in range(len(model["drivers"])):
        rhs += f" + z{i + 1}"
    lines = [f"d{y}/dt = {rhs}", f"{y}(0) = observed {y}(0)"]
    for i, s in enumerate(model["drivers"]):
        z = f"z{i + 1}"
        lines.append(
            f"d{z}/dt = -{model['rates'][i + 1]:.8g} {z} "
            f"{model['latent_gains'][i]:+.8g} {u[s]},   "
            f"{z}(0) = {model['latent_initials'][i]:.8g}"
        )
    return "\n".join(lines)


def render(root: Path, proposals: Path | None = None) -> Path:
    """Read frozen results and draw all validation events on their observed scales."""
    frozen_record = sealed_read(root / "frozen.json")
    frozen = frozen_record["result"]
    audit = sealed_read(root / "latent-audit/evaluation.json")
    if audit["original"] != frozen_record["artifact_sha256"]:
        raise ValueError("control audit refers to a different search")
    result = sealed_read(root / "evaluation.json")
    scalar = sealed_read(root / "scalar/frozen.json")["result"]
    baseline = sealed_read(root / "scalar/evaluation.json")["panels"]["validation"]
    if result["frozen"] != content_hash(frozen):
        raise ValueError("frozen model differs from the evaluated model")
    panel = result["curves"]
    proposal_scores = []
    proposal_link = ""
    if proposals is not None:
        evaluated = sealed_read(proposals / "evaluation.json")
        chosen = sealed_read(proposals / "frozen.json")["result"]
        seed = chosen["selected"]
        if evaluated["frozen"] != content_hash(chosen) or evaluated["selected"] != seed:
            raise ValueError("proposal forecasts differ from training selection")
        if set(panel) != set(evaluated["curves"]):
            raise ValueError("proposal event sets differ")
        proposal_scores = [
            (
                f"20B {seed}",
                chosen["refits"][seed]["confirmation"],
                evaluated["validation"][seed],
            )
        ]
        report = escape(os.path.relpath(proposals / "REPORT.html", root), quote=True)
        proposal_link = (
            f'<p><a href="{report}">Five independent 20B proposals, equations '
            "and forecasts</a>. The training selection used the lowest mean "
            "discovery NMSE among eligible proposals.</p>"
        )
    if set(panel) != set(baseline):
        raise ValueError("forecast event sets differ")
    fig = Figure(figsize=(10.6, 6.4), layout="constrained")
    axes = fig.subplots((len(panel) + 1) // 2, 2, squeeze=False)
    score_rows = []
    for ax, (key, row) in zip(axes.flat, sorted(panel.items()), strict=False):
        ref = baseline[key]
        if row["time"] != ref["time"] or row["observed"] != ref["observed"]:
            raise ValueError("forecast grid or target differs")
        t, y = row["time"], np.asarray(row["observed"])
        pred = np.asarray(row["predictions"]["latent"])
        base = ref["predictions"]["levels_and_changes"]
        lines = [
            ax.plot(t, y, c="#213346", lw=2.4, label="Observed temperature")[0],
            ax.plot(t, base, c="#bb7137", ls=":", lw=2, label="Original scalar search")[
                0
            ],
            ax.plot(t, pred, c="#007d75", ls="--", lw=1.8, label="Latent search")[0],
        ]
        if proposals is not None:
            entry = evaluated["curves"][key]
            if entry["time"] != row["time"] or entry["observed"] != row["observed"]:
                raise ValueError("proposal forecast grid or observation differs")
            forecast = entry["predictions"][seed]
            if "values" not in forecast:
                raise ValueError(f"No complete selected proposal forecast on {key}")
            lines.append(
                ax.plot(
                    t,
                    forecast["values"],
                    c="#9051a5",
                    ls="-.",
                    lw=1.6,
                    label=f"20B {seed}",
                )[0]
            )
        ax.set(title=key, ylabel="Temperature (K)", xlabel="Time (public grid)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
        s = row["scores"]["latent"]
        failures = ", ".join(
            k.replace("_", " ") for k, v in s["features"].items() if v is False
        )
        errors = s["witnesses"]["turn_time_errors"]
        score_rows.append(
            [
                key,
                f"{ref['scores']['levels_and_changes']['nmse']:.5f}",
                f"{s['nmse']:.5f}",
                f"{np.sqrt(np.mean((pred - y) ** 2)):.3f}",
                failures or "Passed",
                ", ".join(f"{v:+.1f}" for v in errors) or "—",
            ]
        )
    for ax in list(axes.flat)[len(panel) :]:
        ax.set_visible(False)
    fig.legend(
        handles=lines, loc="outside upper center", ncols=len(lines), frameon=False
    )
    figure_name = "selected-validation.png" if proposals else "validation.png"
    fig.savefig(root / figure_name, dpi=155)
    scores = _table(
        [
            "Event",
            "Scalar NMSE",
            "Latent NMSE",
            "Latent RMSE (K)",
            "Latent shape checks",
            "Turning time errors",
        ],
        score_rows,
    )
    models = _table(
        ["Latent drivers", "Discovery events passing", "Discovery mean NMSE"],
        [
            [
                ", ".join(c["drivers"]) or "None",
                c["discovery"]["joint_passes"],
                f"{c['discovery']['mean_nmse']:.5f}",
            ]
            for c in frozen["candidates"]
        ],
    )
    checks = sealed_read(root / "scalar/summary.json")["arms"]["levels_and_changes"]
    details = _table(
        [
            "Constructor",
            "Training confirmation passes",
            "Training confirmation NMSE",
            "Validation passes",
            "Validation NMSE",
        ],
        [
            [
                name,
                f"{c['joint_passes']}/{c.get('n', c.get('count'))}",
                f"{c['mean_nmse']:.5g}",
                f"{v['joint_passes']}/{v.get('n', v.get('count'))}",
                f"{v['mean_nmse']:.5g}",
            ]
            for name, c, v in [
                ("Original scalar", checks["confirmation"], checks["validation"]),
                (
                    "Same fitter, zero hidden states",
                    audit["control"]["panels"]["confirmation"],
                    audit["control_validation"],
                ),
                ("Automatic latent", frozen["confirmation"], result["validation"]),
                *proposal_scores,
            ]
        ],
    )
    eq = format_equation(scalar["models"]["levels_and_changes"]["terms"])
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>CSTR-hard · Latent equations and forecasts</title><style>{STYLE}</style>
<main><h1>CSTR-hard from scratch</h1>
<p>Forecast reactor temperature from its initial value and the scheduled inputs
Cf, Tf and Tjf. Reactor concentration and jacket temperature are hidden.</p>
{details}
{proposal_link}
<p>The zero-state comparison was specified after selection. It uses the same
latent-search fitter, all direct input terms, the same events and the same
optimization budget. Its validation error isolates the gain from adding memory
within this equation family.</p>
<h2>Development validation</h2><img src="{figure_name}"
alt="Observed and forecast validation temperatures" style="width:100%">
{scores}
<p>Timing errors are predicted minus observed, in public time units.
NMSE uses the pooled fitting-event temperature variance, averages within each event,
then weights the events equally. The pre-existing forecast criterion requires every
applicable shape check on every event and mean NMSE at most 0.10.</p>
<h2>Selected equations</h2><h3>Original scalar search</h3><pre>{escape(eq)}</pre>
<h3>Automatic latent search</h3><pre>{escape(latent_equations(frozen["model"]))}</pre>
<p>Each hidden state is a signed contribution to the temperature rate, driven by one
public input. These equations model delayed responses. The measurements do not identify
a hidden state as reactor concentration or jacket temperature, or quantify reaction heat
separately from other heat sources.</p>
<h2>How the equations were selected</h2>
<p>The scalar pipeline retained its existing four-term limit and fit procedure.
The separate latent constructor supplied a generic first-order relaxation equation,
enumerated zero to two states and every unordered assignment of input drivers, and
fitted shared coefficients. The eight fitting events, four discovery events, and
four confirmation events were disjoint. For the latent search, more discovery events
passing all shape checks ranked first, then lower discovery NMSE, then fewer hidden
states. The selected graph was fitted on twelve events before confirmation and all
sixteen before validation. The shared hidden initials apply to every event.</p>
{models}
<p>The scalar and latent searches use different fitting objectives.
Neither uses previous fitted models, hidden trajectories or simulator equations.
The final test remained closed.</p>
<p><a href="frozen.json">Full precision model and training decisions</a> ·
<a href="evaluation.json">Saved development forecasts</a> ·
<a href="latent-audit/evaluation.json">Zero-state and integration audits</a> ·
<a href="scalar/frozen.json">Scalar model and decisions</a></p></main></html>"""
    out = root / "REPORT.html"
    out.write_text(content)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--proposals", type=Path)
    args = parser.parse_args()
    print(render(args.root, args.proposals))
