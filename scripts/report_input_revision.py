"""Render the sealed paired-response experiment without reading public data."""

from __future__ import annotations

import argparse
import json
from base64 import b64encode
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_automatic_construction import STYLE, UNITS, _plot
from scripts.report_t2_meal_revision_policy import _table
from scripts.run_input_revision import ROOT


def _figure(root: Path, before: list, after: list, pair: dict) -> str:
    """Show real-event differences next to the absolute level with administration."""
    fig = Figure(figsize=(11, 8.3), layout="constrained")
    axes = fig.subplots(3, 2, sharex=True)
    first, second = (
        {r["trajectory_id"]: r for r in group} for group in [before, after]
    )
    on, off = pair["on"], pair["off"]
    time = first[on]["time"]
    for j, name in enumerate(("I", "U", "Gp")):
        for i, label in enumerate(
            ["Difference between the two runs", "Run with infusion"]
        ):
            ax = axes[j, i]
            if j == 0:
                ax.set_title(label, loc="left", fontsize=12, pad=12)
            ax.axvline(pair["peak_time"], color="#999da7", lw=0.8, ls=":")
            for group, field, line, color, ls in [
                (first, "observed", "Observed", "#193448", "-"),
                (first, "predicted", "Before", "#cd5a19", "--"),
                (second, "predicted", "After", "#007469", "-"),
            ]:
                y = np.asarray(group[on][field][name])
                if i == 0:
                    y = y - group[off][field][name]
                ax.plot(
                    time,
                    y,
                    ls=ls,
                    lw=2.8 if field == "observed" else 1.9,
                    color=color,
                    label=line,
                )
            if i == 0:
                ax.set_ylabel(UNITS[name], fontsize=10)
            if j == 2:
                ax.set_xlabel("Time (min)")
            ax.set_xlim(time[0], time[-1])
            ax.tick_params(length=0, labelsize=9)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=0.7, color="#d6e2e3")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncol=3,
        frameon=False,
    )
    path = root / "contrast.png"
    fig.savefig(path, dpi=145)
    fig.clear()
    data = b64encode(path.read_bytes()).decode()
    return (
        '<div class="scroll"><img alt="Observed and fitted responses" '
        f'src="data:image/png;base64,{data}"></div>'
    )


def _detail(title: str, value: dict) -> str:
    return (
        f"<details><summary>{escape(title)}</summary>"
        f"<pre>{escape(json.dumps(value, indent=2))}</pre></details>"
    )


def _attempts(edits, chosen):
    rows = []
    for key, r in sorted(edits.items()):
        spec = r["spec"]
        info = spec["revision"]
        m = r["audit"].get("targets", {}).get(info["target"])
        point = m["pairs"][0] if m else {}
        rows.append(
            [
                key + ("  ✓" if key == chosen else ""),
                len(info["free"]),
                f"{point['predicted']:+.3f}" if point else "—",
                f"{point['rmse']:.3f}" if point else "—",
                ", ".join(r["audit"]["reasons"]) or "Passed",
            ]
        )
    return _table(
        [
            "Parent and edit",
            "New coefficients",
            "Predicted ΔI",
            "ΔI RMSE",
            "Training check",
        ],
        rows,
    )


def _body(root, plan, frozen, scores, edits):
    chosen = scores["chosen"]
    if not chosen:
        return "<h1>The program abstained</h1>" + _detail("Training decision", frozen)
    if chosen not in edits:
        return "<h1>Input already covered</h1>" + _detail("Training decision", frozen)
    key = scores["parent"]
    before, after = (scores["results"][n] for n in (key, chosen))
    finding = frozen["findings"][key]
    target = finding["target"]
    audit = edits[chosen]["audit"]
    point = finding["targets"][target]["pairs"][0]
    new = audit["targets"][target]["pairs"][0]
    contract = plan["settings"]["inputs"]["system"]["contract"]
    revised = after["spec"]["revision"]
    pars = after["parameters"]
    terms = []
    if revised["form"] != "direct":
        tau = np.exp(-pars[revised["free"][0]])
        terms.append(f"{tau:.4f} dZ/dt = u - Z     Z(0) = u(0)")
    inputs = {"direct": ["u"], "filtered": ["Z"], "both": ["u", "Z"]}[revised["form"]]
    gains = revised["free"][-len(inputs) :]
    rhs = " ".join(f"{pars[g]:+.4f} {x}" for g, x in zip(gains, inputs, strict=True))
    terms.append(f"d{target}/dt = original RHS {rhs}")
    validation = {
        cid: {r["trajectory_id"]: r for r in scores["results"][cid]["val"]["curves"]}
        for cid in (key, chosen)
    }
    max_prior = max(
        v for each in scores["reference_difference"].values() for v in each.values()
    )
    training_count = sum(
        max(d.values()) == 0 for d in scores["train_difference"].values()
    )
    good = sum(
        not r["reasons"] for k, r in scores["profile_results"].items() if k in edits
    )
    plot = _figure(root, before["train"]["curves"], after["train"]["curves"], point)
    stats = _table(
        [
            "Training target",
            "Original RMSE / SD",
            "Revised RMSE / SD",
            "Largest observed change",
            "Before at that time",
            "After at that time",
        ],
        [
            [
                k,
                f"{entry['error_sd']:.5f}",
                f"{audit['targets'][k]['error_sd']:.5f}",
                f"{entry['pairs'][0]['observed']:+.4f}",
                f"{entry['pairs'][0]['predicted']:+.4f}",
                f"{audit['targets'][k]['pairs'][0]['predicted']:+.4f}",
            ]
            for k, entry in finding["targets"].items()
        ],
    )
    table = _table(
        ["Measure", "Before", "After"],
        [
            [label, *(f"{result[split][field]:.8f}" for result in (before, after))]
            for label, split, field in [
                ("Training NMSE · all", "train", "nmse"),
                ("Training NMSE · meals", "train", "meal_event_nmse"),
                ("Validation NMSE · all", "val", "nmse"),
                ("Validation NMSE · meals", "val", "meal_event_nmse"),
            ]
        ]
        + [
            [
                label,
                *(f"{result['val']['meals'][field]:.3f}" for result in (before, after)),
            ]
            for label, field in [
                ("Validation peak time MAE (min)", "peak_time_mae_min"),
                ("Validation rise MAE (pmol/L)", "rise_mae"),
            ]
        ],
    )
    return f"""
    <h1>Can the model respond to administered insulin?</h1>
    <p class="lead">At minute {point["peak_time"]:g} the measured difference was
    <b>{point["observed"]:+.2f} pmol/L</b>. The original forecast gave
    {point["predicted"]:+.3f}. The revision gave <b>{new["predicted"]:+.2f}</b>.
    The error over the response fell from {point["rmse"]:.3f} to {new["rmse"]:.3f}
    pmol/L RMSE.</p>
    <p class="warning">Only one training event has infusion. We fitted the new
    coefficients
    on that same contrast. No validation event tests the new response.
    A new dose or schedule could behave differently.</p>
    <nav><a href="#detect">Detection</a><a href="#change">Equation change</a>
    <a href="#protect">Meal forecasts</a><a href="#audit">Independent checks</a></nav>
    {plot}
    <p class="caption">Left panels subtract {escape(point["off"])} from
    {
        escape(point["on"])
    }. The vertical line marks the largest observed insulin difference.
    The right panels show absolute predictions. Both runs had the same meal and measured
    initial values. Supplied tissue glucose and endogenous production also changed.
    The measured difference includes those changes.</p>
    <section id="detect"><h2>How the algorithm found the error</h2>
    <p>The constructor used the public prompt and training file. It interpreted
    “{escape(contract["input_evidence"])}” as requiring coverage of all declared inputs.
    The prompt names the meal pathway and the delayed effect of plasma insulin on
    disposal. It does not name a receiving equation for administered insulin.</p>
    <p>Of {len(frozen["parents"])} fits, {len(frozen["findings"])} passed the original
    forecast checks. The code compared events with matching starts and just one
    changed input. It divided the RMSE of each predicted difference by the
    training standard deviation for that target. The largest score
    identified
    <b>{escape(target)}</b> as the equation to edit in the selected parent.</p>
    {stats}
    <p class="caption">The last three columns use the physical units in the plots.
    The scoring window starts at the first active sample. The time of the largest
    observed change can differ by target.</p>
    {_detail("Extracted task requirements and assumptions", contract)}</section>
    <section id="change"><h2>What changed in the equations</h2>
    <p>We programmed three possible additions. The algorithm tried the input directly,
    a delayed response, and both together. It fitted only new coefficients to the
    difference curve. The chosen model is <b>{escape(chosen)}</b>. Here u denotes
    the administered insulin rate.</p>
    <pre>{escape(chr(10).join(terms))}</pre>
    <p>For the combined form the direct term raises insulin at onset. The filtered
    term opposes part of that effect as exposure accumulates. This mathematical
    explanation leaves the physiological interpretation open.</p>
    <p>Each edit had to retain the existing mechanism and numerical checks, reproduce
    the
    parent with the input removed, and avoid raising any event NMSE by more than 10%.
    The paired RMSE had to improve and stay below half the RMS of the observed
    difference.
    Error at its largest magnitude could be at most 20%. These are design choices.</p>
    {_attempts(edits, chosen)}
    <p class="caption">✓ marks the frozen choice. Among parents with an adequate edit,
    the rule favors lower original training NMSE. Within one parent, fewer added
    coefficients come first, then lower paired error.</p>
    {
        _detail(
            "Exact fitted model and initial conditions",
            {
                "graph": after["spec"]["graph"],
                "formula": after["spec"]["formula"] | {"parameters": pars},
            },
        )
    }</section>
    <section id="protect"><h2>Did the meal forecasts change?</h2>
    <p>All three target forecasts were identical on {training_count} training events.
    On validation the maximum absolute change across every time, event and target
    relative to the previous four-task winner was <b>{max_prior:.6g}</b>. This follows
    from zero administered input and unchanged parent coefficients.</p>
    {table}
    {_plot(root, "t2-easy", validation, [(key, "Before"), (chosen, "After")])}
    </section><section id="audit"><h2>Checks after selection</h2>
    <p>The archived profiles entered only after the training decision was sealed.
    {good} of {len(frozen["qualified"])} qualified revisions passed the independent
    profile check. That check covers meal to glucose, insulin through a distinct
    memory to disposal, the supplied disposal component, and local directions.
    It cannot establish the physiological identity of the new state.</p>
    {
        _detail(
            "Independent check of the selected equations",
            scores["profile_results"][chosen],
        )
    }
    {_detail("Complete training decision and pair diagnostics", frozen)}
    </section>"""


def render(root: Path) -> Path:
    """Only accept artifacts from one frozen run."""
    plan, frozen, scores = (
        sealed_read(root / f"{name}.json") for name in ("plan", "frozen", "scores")
    )
    if (
        scores["frozen"] != frozen["artifact_sha256"]
        or frozen["plan"] != plan["artifact_sha256"]
        or scores["test_data_opened"]
        or scores["chosen"] != frozen["selection"]
    ):
        raise ValueError("Mismatched scores or selection")
    edits = {k: sealed_read(root / "edits" / f"{k}.json") for k in frozen["edits"]}
    if any(r["artifact_sha256"] != frozen["edits"][k] for k, r in edits.items()):
        raise ValueError("Mismatched edit")
    path = root / "REPORT.html"
    body = _body(root, plan, frozen, scores, edits)
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Automatic input revision · T2-easy</title><style>{STYLE}
    pre{{background:#eef5f4;padding:1em}}header{{letter-spacing:.06em}}</style>
    <main><header>PHASE C &nbsp; / &nbsp; T2-EASY / TRAINING AND VALIDATION</header>
    {body}<footer>Training decision SHA-256 · {frozen["artifact_sha256"]}</footer>
    </main></html>""")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    print(render(p.parse_args().root))
