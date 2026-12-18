"""Render the sealed diagnosis results offline without selecting an error threshold."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_revision_rehearsal import STYLE, table
from scripts.report_specification_evidence import GREEN, RUST, image

DESIGNS = {"A": "Height 1", "AB": "Heights 1 and 3", "repeated": "Both, four times"}


def _fraction(k: int, n: int) -> str:
    return f"{k:,} / {n:,} ({k / n:.1%})" if n else "—"


def _control(controls: dict) -> str:
    rows, checks, design = [], [], []
    for key, label in DESIGNS.items():
        c = controls[key]
        r = c["crossed"]
        n = c["n"]
        for variant, summary in [("Statistical", r), ("Cautious", r["review"])]:
            rows.append(
                [
                    label,
                    variant,
                    _fraction(summary["detected_wrong"], r["wrong_supported"]),
                    _fraction(summary["false_spec"], r["correct"]),
                    _fraction(summary["detected_family"], r["missing_family"]),
                    _fraction(summary["false_family"], n - r["missing_family"]),
                ]
            )
        checks.append(
            [
                label,
                _fraction(c["true_kept"], n),
                c["empty"],
                c["singleton"],
                r["false_accusation"],
                r["review"]["either_false"],
            ]
        )
        design.append(
            [label, *[f"{x['max_power']:.1%}" for x in c["design"]["claims"]]]
        )
    detail = []
    for x in controls["AB"]["crossed"]["cross"]:
        actions = x["actions"]
        counts = [
            actions.get(k, 0)
            for k in (
                "keep original",
                "review specification",
                "expand family",
                "review both",
                "either revision",
                "retain alternatives",
                "seek distinguishing data",
                "check wider family and observation assumptions",
            )
        ]
        detail.append(
            [
                "Correct" if x["correct"] else "Incorrect",
                "Yes" if x["covered"] else "No",
                x["n"],
                *counts,
            ]
        )
    return (
        """
    <h2>1 &nbsp; Two separate questions about the same system</h2>
    <p>The hidden response follows <b>dx/dt = k(f(u) &minus; x)</b>. The measurement is
    <b>y = du + gx + noise</b>. A specification states whether an immediate term
    and a memory term exist. Each statement has a 20% chance of being wrong.
    Independently, the initial equations allow f(u) = u. The wider search adds
    f(u) = 2u/(1+u). Every true combination is among the 27 candidates.</p>
    <p><b>Statistical</b> flags require a nonempty confidence set with no model
    on the questioned side. <b>Cautious</b> recommendations additionally defer
    a flag when a surviving model and an opposing candidate are too close to
    support 80% power at a 5% false alarm rate. This is a policy choice.</p>
    """
        + table(
            [
                "Interventions",
                "Decision",
                "Wrong specification detected",
                "Correct specification flagged",
                "Missing family detected",
                "Adequate family flagged",
            ],
            rows,
        )
        + """
    <h3>What the measurements can distinguish</h3>
    <p>These are upper bounds on detection for the <b>hardest pair</b>
    across the full set, computed before using the observations. The averages
    above can be higher. At height 1 the two drives agree exactly. More repeats
    of that single pulse cannot resolve their difference.</p>
    """
        + table(
            [
                "Interventions",
                "Immediate response",
                "Memory present",
                "Saturating drive",
            ],
            design,
        )
        + """
    <details open><summary>What happened when both causes could occur?</summary>
    <p>Counts for the cautious rule with heights 1 and 3. “Either” means a
    compliant expansion and a noncompliant original both survive, while no
    original satisfies the specification and fits. “Empty” triggers a check
    of the wider family and measurement assumptions.</p>
    """
        + table(
            [
                "Specification",
                "True model in initial set",
                "Cases",
                "Keep",
                "Review spec",
                "Expand",
                "Both",
                "Either",
                "Retain alternatives",
                "Seek data",
                "Empty",
            ],
            detail,
        )
        + """</details>
    <details><summary>Coverage and false alarms</summary>
    <p>The confidence set covers the true candidate with probability at least
    95% for one study under the stated error model and coverage assumptions.
    A false alarm below means at least one incorrect challenge in a system.</p>
    """
        + table(
            [
                "Interventions",
                "Truth retained",
                "Empty",
                "Only one left",
                "False alarms",
                "False alarms after caution",
            ],
            checks,
        )
        + "</details>"
    )


def _timing_figure() -> str:
    fig = Figure(figsize=(10, 3.1), layout="constrained")
    for keep, ax in zip((True, False), fig.subplots(1, 2), strict=True):
        t = np.linspace(0.85, 1.295, 540)
        x = 1 - np.exp(-60 * np.maximum(t - 1, 0))
        ax.step(
            [0.85, 1, 1.29],
            [0, 1, 1],
            where="post",
            c=RUST,
            ls="--",
            lw=2,
            label="Immediate",
        )
        ax.plot(t, x, lw=2.4, c=GREEN, label="Fast memory")
        samples = np.arange(0.875, 1.3, 0.125)
        if not keep:
            samples = samples[samples != 1]
        ax.scatter(
            samples,
            (samples >= 1).astype(float),
            facecolors="white",
            edgecolors=RUST,
            s=72,
            zorder=4,
        )
        ax.scatter(
            samples,
            1 - np.exp(-60 * np.maximum(samples - 1, 0)),
            c=GREEN,
            s=21,
            zorder=5,
        )
        ax.set(
            title="Switch sampled" if keep else "Switch missed",
            xlabel="Time",
            ylim=(-0.12, 1.16),
        )
        ax.spines[["top", "right"]].set_visible(False)
    fig.axes[0].set_ylabel("Noiseless response")
    fig.axes[1].legend(loc="lower right", frameon=False)
    return image(
        fig, "Sampling at the switch separates direct response from fast memory"
    )


def _fast(fast: dict, stress: dict) -> str:
    rows = []
    for key, name in (("complete", "Yes"), ("without_switches", "No")):
        for subset in ["limited", "expanded"]:
            r = fast[key][subset]
            rows.append(
                [
                    name,
                    subset,
                    r["empty"],
                    r["mixed"],
                    r["need_data"],
                    _fraction(r["false_spec"], r["n"]),
                    r["reviews"],
                ]
            )
    p = fast["without_switches"]["power_ceiling"]
    s = stress["cases"]
    return (
        f"""
    <h2>2 &nbsp; When a correct specification looks wrong</h2>
    <p>The true system has memory only, with k = 60. The limited set allows
    k = 0.5 or 1.5. The expanded set also allows 60. The figure shows the
    first rise. Markers show the two hypotheses at the sampled times.</p>
    {_timing_figure()}
    <p>Removing just the observations at the start and end of each pulse makes
    the immediate and fast responses almost identical. Even the best test for
    this pair has at most <b>{p:.2%} power</b> at 5% size. No procedure can
    reliably separate the pair with these measurements and this noise.</p>
    """
        + table(
            [
                "Switches sampled",
                "Rate set",
                "Empty",
                "Both answers survive",
                "Weak distinction",
                "False spec flags",
                "Cautious reviews",
            ],
            rows,
        )
        + f"""
    <p>Columns can overlap. The caution rule cannot protect against a rival
    missing from the search. It can also miss a hard pair when neither member
    survives. The design bound above still applies to the original pair.</p>
    <details><summary>Continuous parameters and missing time scales</summary>
    <p>At a true gain of 0.75, testing only 0.5 and 1 excluded the original
    linear grid {s["off_grid"]["linear_grid_excluded"]:,} times with a surviving
    alternative. Covering the interval [0.5, 0.75] around its lower end with
    a certified prediction radius retained that cell in
    {_fraction(s["bounded_cell"]["cell_kept"], s["bounded_cell"]["n"])}.
    With k = 8 and both switches sampled, the limited set was empty
    {s["fast_memory"]["empty"]:,} times.</p></details>"""
    )


def _label(c: dict) -> str:
    return f"{c['kind']} {c['source']}" + (f" → {c['target']}" if c["target"] else "")


def _error(v: dict | None) -> str:
    return f"{v['error']:.8g}" if v is not None else "—"


def _folds(folds: dict) -> str:
    if not folds:
        return ""
    rows, details, absent = [], [], []
    for label, f in sorted(folds.items()):
        if not f["variants"]:
            absent.append(label)
            continue
        first = f["first"]
        tags = [_label(c) for c in f["claims"]]
        floors = f["floor"]["claims"]
        pairs = f["path"][-1]["claims"]
        indist = [
            tag for tag, x in zip(tags, pairs, strict=True) if x.get("distance") == 0
        ]
        name = label + (" †" if f["diagnostic_only"] else "")
        rows.append(
            [
                name,
                *[
                    _error(first[k])
                    for k in (
                        "original_met",
                        "original_violated",
                        "extra_met",
                        "extra_violated",
                    )
                ],
                ", ".join(indist) or "—",
            ]
        )
        changes = []
        for step in f["path"]:
            if not changes or step["action"] != changes[-1][-1]:
                changes.append(
                    [f"{step['tolerance']:.9g}", len(step["survivors"]), step["action"]]
                )
        clauses = [
            [
                tag,
                _error(floor["yes"]),
                _error(floor["no"]),
                f"{x['distance']:.6g}" if "distance" in x else "—",
            ]
            for tag, floor, x in zip(tags, floors, pairs, strict=True)
        ]
        details.append(
            f"""<details><summary>{escape(name)}</summary>
        <p>Omitted training events {escape(", ".join(f["events"]))}.
        Maximum discrepancy between integration grids {f["max_grid_gap"]:.3g}.</p>
        """
            + table(["Claim", "With", "Without", "Closest opposing pair"], clauses)
            + table(
                ["Tolerance at action change", "Survivors there", "Conditional action"],
                changes,
            )
            + "<p>Untested requirements &nbsp; "
            + escape(" · ".join(f["untested"]) or "—")
            + "</p></details>"
        )
    return (
        """
    <h2>3 &nbsp; What the saved training events can tell us</h2>
    <p>Each entry is the smallest tolerance needed by that group of forecasts.
    We divide post-initial RMSE by the target's fitting scale and take the
    maximum across omitted events and targets. Lower is better. We use every
    tolerance at which the surviving set changes. No cutoff was selected.
    “Meets” refers only to the typed input and pathway claims.</p>
    <p>A probe mixes one output equally with its exponentially filtered
    prediction. The time constant is 10% of the event duration. This tests
    a change in the readout while preserving each underlying graph.
    All coefficients remain fixed. † marks diagnostic-only fits.</p>
    """
        + table(
            [
                "Training split",
                "Original meets",
                "Original violates",
                "Probe meets",
                "Probe violates",
                "Identical opposing predictions",
            ],
            rows,
        )
        + """
    <p>“Identical” means at least one pair differing on that claim has exactly
    the same sampled predictions. This says nothing about other designs.
    The threshold intervals below describe compatibility within these fixed
    candidates. They cannot determine whether a different fit would pass.</p>
    <p>No selected fit &nbsp; """
        + escape(", ".join(absent))
        + "</p>"
        + "".join(details)
    )


def render(root: Path) -> Path:
    """Produce a standalone report tied to the same sealed study."""
    r = sealed_read(root / "results.json")
    if r["plan"] != sealed_read(root / "plan.json")["artifact_sha256"]:
        raise ValueError("Study identity differs")
    out = root / "REPORT.html"
    out.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Which assumption failed?</title><style>{STYLE}</style>
    <header>PHASE C &nbsp; / &nbsp; TRAINING ONLY &nbsp; / &nbsp; 18 DEC 2026</header>
    <h1>Which assumption failed?</h1>
    <p><b>Keep every explanation that the data still permit.</b>
    Challenge a requirement only if every surviving model violates it.
    Expand the equation family when only extended candidates remain.
    When nothing survives, investigate coverage and observation errors
    before attributing blame.</p>
    {_control(r["controls"])}{_fast(r["fast"], r["stress"])}{_folds(r["folds"])}
    <p>Sealed result <code>{escape(r["artifact_sha256"])}</code></p></html>""")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
