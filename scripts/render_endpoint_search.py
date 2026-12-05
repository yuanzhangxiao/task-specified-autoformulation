"""Render a matched comparison of protecting recovery during and after fitting."""

from __future__ import annotations

import argparse
import hashlib
from fractions import Fraction
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.trajectory_shape_revision import measure_shape
from scripts.report_bounded_rehearsal import STYLE, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_memory_paths import _frames, contrast_curves, equation
from scripts.report_witness_nonlinear import _figure
from scripts.run_turn_constrained_memory import prior
from scripts.run_witness_memory_paths import _panel

ARMS = {"control": "Checked after fitting", "constrained": "Enforced during fitting"}
COLORS = {"Observed": "#172733", "control": "#287196", "constrained": "#bd512e"}


def _pct(x):
    return "—" if x is None else f"{100 * x:.4g}%"


def _maxima(group):
    return {arm: group[arm]["best"] for arm in ARMS if group[arm]["best"] is not None}


def _counts(group):
    rows = []
    for arm, label in ARMS.items():
        g = group[arm]
        fractions = g["fractions"]
        b = g["best"]
        rows.append(
            [
                label,
                sum(r["cells"] - r["skipped"] for r in fractions),
                sum(r["verified"] for r in fractions),
                sum(r["eligible"] for r in fractions),
                sum(r["reversed_eligible"] for r in fractions),
                _pct(b["realized"]) if b else "—",
                number(b["fit_nmse"]) if b else "—",
            ]
        )
    return _table(
        [
            "Use of protected endpoints",
            "Unpruned combinations",
            "Verified fits",
            "Met fitting checks",
            "Met checks and reproduced both signs",
            "Best verified recovery",
            "NMSE of that fit",
        ],
        rows,
    )


def _comparison_table(group):
    first = group["control"]["fractions"]
    second = group["constrained"]["fractions"]
    rows = []
    for a, b in zip(first, second, strict=True):
        if any(a[k] != b[k] for k in ("fraction", "cells", "skipped")):
            raise ValueError("The two arms must compare identical fitting slots")
        rows.append(
            [
                _pct(a["fraction"]),
                a["cells"] - a["skipped"],
                a["reversed_eligible"],
                b["reversed_eligible"],
                a["verified"],
                b["verified"],
            ]
        )
    return (
        "<details><summary>Fits at each required reversal fraction</summary>"
        + _table(
            [
                "Requested",
                "Unpruned per arm",
                "After fit, eligible reversals",
                "During fit, eligible reversals",
                "After fit, verified",
                "During fit, verified",
            ],
            rows,
        )
        + "</details>"
    )


def _plot_curve(ax, x, y, label):
    ax.plot(
        x,
        y,
        linewidth=2 if label == "Observed" else 1.7,
        color=COLORS[label],
        label=ARMS.get(label, label),
        linestyle={"Observed": "-", "control": "--", "constrained": "-."}[label],
    )


def _format_axis(ax, xlabel, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#e1e7e9", linewidth=0.65)


def _contrast(root, name, group, data, target, unit):
    best = _maxima(group)
    if not best:
        return "<p>Neither arm produced a protected fit reproducing both signs.</p>"
    frames = _frames(
        data, group["events"], target, {k: v["model"] for k, v in best.items()}
    )
    content = []
    for j, witness in enumerate(group["witnesses"]):
        t, measured, estimates = contrast_curves(frames, witness["weights"])
        if not np.array_equal(t, witness["time"]) or not np.allclose(
            measured, witness["observed"], atol=1e-10, rtol=0
        ):
            raise ValueError(
                "Displayed contrast differs from the registered fitting events"
            )
        lo, hi = int(np.argmin(measured)), int(np.argmax(measured))
        fig = Figure(figsize=(10, 3.9), dpi=150, layout="constrained")
        ax, zoom = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.6, 1]})
        rows = []
        for label, y in ({"Observed": measured} | estimates).items():
            for axis in (ax, zoom):
                _plot_curve(axis, t, y, label)
            rows.append(
                [
                    ARMS.get(label, label),
                    number(y[hi]),
                    number(y[lo]),
                    _pct(min(y[hi] / measured[hi], y[lo] / measured[lo])),
                ]
            )
            if label in best:
                extrema = best[label]["extrema"][2 * j : 2 * j + 2]
                for i, point in zip((lo, hi), extrema, strict=True):
                    if not np.isclose(y[i], point["predicted"], atol=1e-9, rtol=1e-9):
                        raise ValueError(
                            "Saved reversal differs from its equation replay"
                        )
        left, right = sorted([t[lo], t[hi]])
        margin = max(0.5 * (right - left), 0.025 * (t[-1] - t[0]))
        zoom.set_xlim(max(t[0], left - margin), min(t[-1], right + margin))
        for axis, title in (
            (ax, "Entire fitting trajectory"),
            (zoom, "Observed reversal"),
        ):
            _format_axis(axis, "Time", f"Weighted {target} ({unit})")
            axis.set_title(title, fontsize=11)
            axis.axhline(0, color="#959c9d", linewidth=0.65)
            for i in (lo, hi):
                axis.axvline(t[i], color="#b4bbba", linewidth=0.7, linestyle=":")
        fig.legend(
            *ax.get_legend_handles_labels(),
            loc="outside upper center",
            ncols=3,
            frameon=False,
            fontsize=9,
        )
        path = root / f"{name}-reversal-{j}.png"
        fig.savefig(path)
        weights = ", ".join(
            f"{e} ({float(Fraction(w)):+.4g})" for e, w in witness["weights"].items()
        )
        content.append(
            _table(
                [
                    "Fitting example",
                    f"At {number(t[hi])} ({unit})",
                    f"At {number(t[lo])} ({unit})",
                    "Recovered at both extrema",
                ],
                rows,
            )
            + f"<figure><img src='{path.name}' alt='Measured and fitted reversal'>"
            f"<figcaption>Event weights {escape(weights)}.</figcaption></figure>"
        )
    for arm, row in best.items():
        content.append(
            f"<details><summary>{ARMS[arm]} · fitted equation</summary>"
            f"<p>Candidate {escape(row['id'])}, requested {_pct(row['fraction'])}, "
            f"fitting NMSE {number(row['fit_nmse'])}.</p>"
            f"<pre>{escape(equation(row['model']))}</pre></details>"
        )
    return "".join(content)


def _example(arms, maximum):
    """Find the first fraction above the old maximum losing just one endpoint."""
    ranked = []
    for key, row in arms["control"].items():
        lost = row.get("lost_features", [])
        if (
            len(lost) != 1
            or lost[0][1] not in ("late_change", "terminal_level")
            or row["fraction"] <= maximum
            or not row["reversed"]
        ):
            continue
        counterpart = arms["constrained"][key]
        rank = (
            row["fraction"],
            "fit_nmse" not in counterpart,
            not counterpart.get("eligible", False),
            row["fit_nmse"],
            key,
        )
        ranked.append((rank, key, lost[0]))
    return min(ranked)[1:] if ranked else None


def _recovery(root, control, name, group, arms, data, summary):
    """Replay a matched model before and after enforcing its endpoint condition."""
    target, unit = summary["target"], summary["unit"]
    old = group["control"]["best"]
    target_case = _example(arms, old["fraction"] if old else 0)
    if not target_case:
        return ""
    key, (event, feature) = target_case
    models = {}
    for arm, folder in (("control", control), ("constrained", root)):
        if "fit_nmse" in arms[arm][key]:
            result = sealed_read(folder / name / "fits" / f"{key}.json")["result"]
            models[arm] = result["model"]
    (frame,) = _frames(data, [event], target, models)
    t = np.asarray(frame["time"])
    obs = np.asarray(frame["observed"])
    scale = float(
        np.std(np.concatenate([data[k]["targets"][target] for k in group["events"]]))
    )
    ref = measure_shape(t, obs, obs, scale)["witnesses"]
    start, tol = ref["tail_start"], ref["level_tolerance"]
    fig = Figure(figsize=(10, 4.15), dpi=150, layout="constrained")
    ax, zoom = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    rows = []
    for label, y in ({"Observed": obs} | frame["predictions"]).items():
        y = np.asarray(y)
        stats = measure_shape(t, obs, y, scale)
        for axis in (ax, zoom):
            _plot_curve(axis, t, y, label)
        features = stats["features"]
        rows.append(
            [
                ARMS.get(label, label),
                number(np.interp(start, t, y)),
                number(y[-1]),
                number(y[-1] - np.interp(start, t, y)),
                "—"
                if label == "Observed"
                else ("Pass" if features[feature] else "Fail"),
            ]
        )
    ax.axvspan(start, t[-1], color="#b4cbb8", alpha=0.24, zorder=-1)
    zoom.set_xlim(start, t[-1])
    u = t >= start
    near = np.concatenate(
        [np.asarray(v)[u] for v in [obs, *frame["predictions"].values()]]
    )
    span = max(np.ptp(near), 1e-9)
    zoom.set_ylim(min(near) - 0.13 * span, max(near) + 0.13 * span)
    for axis, title in ((ax, event), (zoom, "Late window")):
        _format_axis(axis, "Time", f"{target} ({unit})")
        axis.set_title(title, fontsize=11)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="outside upper center",
        ncols=3,
        frameon=False,
        fontsize=9,
    )
    path = root / f"{name}-matched-recovery.png"
    fig.savefig(path)
    measured_value = (
        float(obs[-1]) if feature == "terminal_level" else ref["observed_late_change"]
    )
    row = arms["constrained"][key]
    outcome = (
        f"The constrained fit lost {len(row['lost_features'])} previously satisfied "
        f"shape checks and had fitting NMSE {number(row['fit_nmse'])}."
        if "fit_nmse" in row
        else f"The constrained fit returned {escape(row['status'])}."
    )
    if "fit_nmse" in row:
        decisions = [
            fold["constrained"]
            for fold in summary["folds"].values()
            if fold["events"]["fitting"] == group["events"]
        ]
        eligible = sum(key in d["eligible_revisions"] for d in decisions)
        selected = sum(d["selected"] == key for d in decisions)
        outcome += (
            f" Its full fitting screen {'passed' if row['eligible'] else 'failed'}. "
            f"It qualified on {eligible} of {len(decisions)} selection panels "
            f"and was selected on {selected}."
        )
    return (
        "<h3>What changed on the previously missed fitting event?</h3>"
        f"<p>At {_pct(arms['control'][key]['fraction'])}, the control lost "
        f"only the {escape(feature.replace('_', ' '))} check on {escape(event)}. "
        "The comparison uses identical rates and terms. "
        f"{outcome}</p>"
        + _table(
            [
                "Forecast",
                f"{target} at {number(start)} ({unit})",
                f"Final {target} ({unit})",
                f"Change from {number(start)} to {number(t[-1])} ({unit})",
                feature.replace("_", " ").capitalize(),
            ],
            rows,
        )
        + f"<figure><img src='{path.name}' alt='Event forecast and late recovery'>"
        f"<figcaption>Cell {escape(key)}. The acceptable range for this "
        f"{escape(feature.replace('_', ' '))} is {number(measured_value - tol)} to "
        f"{number(measured_value + tol)} {escape(unit)}.</figcaption></figure>"
    )


def _ceiling_report(root, name, group):
    """Show an optional fixed-rate certificate only on the matching fitting panel."""
    path = root / name / "linear-ceiling" / "summary.json"
    if not path.exists():
        return ""
    audit, plan = sealed_read(path), sealed_read(path.with_name("plan.json"))
    roster = sealed_read(root / name / "roster.json")
    if (
        audit["plan"] != plan["artifact_sha256"]
        or plan["source"] != roster["source_fitting"]
        or plan["group"] != name
        or plan["fitting_events"] != group["events"]
    ):
        raise ValueError("Linear ceiling belongs to a different fitting panel")
    counts = audit["counts"]
    text = (
        "<h3>Could other coefficients give a stronger reversal?</h3>"
        "<p>This diagnostic bounds the reversal using the terminal levels, late "
        "changes, turns and quiet-event limits. It allows any coefficients that "
        "satisfy these linear requirements and relaxes the NMSE and nonlinear "
        "shape checks. The bounds apply at the tabulated rate pairs. "
        f"Of {len(audit['rows'])} term/rate combinations, "
        f"{counts.get('certified_infeasible', 0)} were proven infeasible, "
        f"{counts.get('certified_upper', 0)} received a certified upper bound, "
        f"and {counts.get('unresolved', 0)} remained unresolved.</p>"
    )
    if (bound := audit["grid_upper_fraction"]) is not None:
        text += (
            f"<p>Across the entire registered grid, the certified upper bound "
            f"is <strong>{_pct(bound)}</strong> of both observed extrema. "
            "A ceiling above the achieved fraction leaves room for a better "
            "fit under the remaining requirements.</p>"
        )
        largest = [r for r in audit["rows"] if r["result"]["upper_fraction"] == bound]
        if len(largest) == 1:
            r = largest[0]
            text += (
                f"<p>The largest upper bound belongs to "
                f"{escape(' · '.join(r['term']))} at rate pair {r['rate_index']} "
                f"(target feedback {number(r['rates'][0])}, "
                f"memory decay {number(r['rates'][1])}).</p>"
            )
    if best := group["constrained"]["best"]:
        rate = int(best["id"].split("/")[1])
        rows = [
            [
                " · ".join(r["term"]),
                number(r["rates"][0]),
                number(r["rates"][1]),
                r["result"]["status"].replace("_", " "),
                _pct(r["result"]["upper_fraction"]),
            ]
            for r in audit["rows"]
            if r["rate_index"] == rate
        ]
        text += (
            f"<p>At rate pair {rate}, the strongest verified fitting repair "
            f"achieved {_pct(best['realized'])}.</p>"
            + _table(
                [
                    "Input term",
                    "Target feedback",
                    "Memory decay",
                    "Certificate",
                    "Fraction upper bound",
                ],
                rows,
            )
        )
    matched = path.with_name("matched-audit.json")
    if matched.is_file():
        check = sealed_read(matched)
        if (
            check["audit"] != audit["artifact_sha256"]
            or check["matched_search"] != group["search"]
        ):
            raise ValueError("Matched audit belongs to a different fitting search")
        text += (
            f"<p>Applied retrospectively, these bounds could skip {check['excluded']} "
            f"of the {check['live']} fits attempted with endpoint protection. "
            f"They exclude {check['excluded_verified_fits']} verified forecasts and "
            f"leave {check['retained']} combinations to fit. "
            f"<a href='{escape(name)}/linear-ceiling/matched-audit.json'>"
            "Comparison with saved fits</a></p>"
        )
    return (
        text + f"<p><a href='{escape(name)}/linear-ceiling/summary.json'>"
        "Per-rate evidence and exact certificates</a></p>"
    )


def _next_losses(group, outcomes):
    best = group["constrained"]["best"]
    if not best:
        return ""
    following = next(
        (
            r
            for r in group["constrained"]["fractions"]
            if r["fraction"] > best["fraction"]
        ),
        None,
    )
    if not following or following["reversed_eligible"]:
        return ""
    rows = [
        v
        for v in outcomes.values()
        if v.get("reversed")
        and v["fraction"] == following["fraction"]
        and v["fit_nmse"] <= prior.fixed.NMSE_LIMIT
    ]
    text = (
        f"<p>At the next requested fraction, {_pct(following['fraction'])}, "
        "no constrained fit kept all previously successful features."
    )
    if rows:
        closest = min(
            rows, key=lambda v: (len(v["lost_features"]), v["fit_nmse"], v["id"])
        )
        lost = ", ".join(
            f"{feature.replace('_', ' ')} on {e}"
            for e, feature in closest["lost_features"]
        )
        text += (
            f" Among the verified reversals within the fitting NMSE limit, "
            f"the fewest losses occurred in {escape(closest['id'])}, "
            f"which missed {escape(lost)}."
        )
    return text + "</p>"


def _forecasts(root, summary, data):
    rows = []
    additional = []
    target, unit = summary["target"], summary["unit"]
    for name, fold in summary["folds"].items():
        ids = fold["events"]
        group = next(
            g for g in summary["groups"].values() if g["events"] == ids["fitting"]
        )
        scale = float(
            np.std(np.concatenate([data[k]["targets"][target] for k in ids["fitting"]]))
        )
        confirm = [data[k] for k in ids["confirmation"]]
        parent = group["parent_model"]
        baseline = _panel(parent, confirm, target, scale)[0].get("mean_nmse")
        choices = {}
        policies = dict(ARMS)
        if "retained" in fold:
            policies["retained"] = "Keep eligible incumbents"
        for arm, label in policies.items():
            dec = fold[arm]
            rows.append(
                [
                    name,
                    label,
                    dec["selected"] or "None",
                    dec["reason"].replace("_", " "),
                    number(dec["selection_nmse"]),
                    number(dec["confirmation_nmse"]),
                    number(baseline),
                ]
            )
            if dec["selected_model"]:
                score = _panel(dec["selected_model"], confirm, target, scale)[0].get(
                    "mean_nmse"
                )
                if score != dec["confirmation_nmse"]:
                    raise ValueError("The saved confirmation loss differs from replay")
                if arm in ARMS or dec["selected_model"] not in choices.values():
                    choices[label] = dec["selected_model"]
        if (
            group["witnesses"]
            and choices
            and (any(m != parent for m in choices.values()))
        ):
            frames = _frames(
                data, ids["confirmation"], target, {"Parent": parent} | choices
            )
            additional.append(
                f"<h3>{escape(name)} confirmation trajectories</h3>"
                + _figure(root, f"{name}-selected", frames, target, unit)
            )
    return _table(
        [
            "Training rotation",
            "Endpoint treatment",
            "Selected model",
            "Decision",
            "Selection NMSE",
            "Confirmation NMSE",
            "Scalar parent confirmation NMSE",
        ],
        rows,
    ) + "".join(additional)


def render(root: Path, public: Path, control: Path):
    """Replay the sealed forecasts and produce a local, standalone HTML report."""
    summary = sealed_read(root / "summary.json")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Protecting recovery during fitting</title>"
        f"<style>{STYLE}</style></head><body>"
        "<h1>Does protecting recovery during fitting improve the reversal?</h1>"
    ]
    if summary["status"] == "complete":
        plan = sealed_read(root / "plan.json")
        control_plan = sealed_read(control / "plan.json")
        if (
            plan["artifact_sha256"] != summary["plan"]
            or control_plan["artifact_sha256"] != plan["reference"]
            or hashlib.sha256((public / "train.json").read_bytes()).hexdigest()
            != plan["train_sha256"]
        ):
            raise ValueError("Report inputs do not match the sealed experiment")
        data = prior.fixed.pilot.load_rows(public, "train")
        for name, g in summary["groups"].items():
            if not g["control"]["fractions"]:
                continue
            results = sealed_read(root / name / "search.json")
            if results["artifact_sha256"] != g["search"]:
                raise ValueError("Search rows differ from the selected fitting group")
            parts.extend(
                [
                    "<p>Both arms use the same training events, equations, rates and "
                    "requested amplitudes. The second arm enforces the terminal values "
                    "and late changes that the parent already matches while fitting "
                    "the coefficients. Whole-event replay checks both arms.</p>",
                    f"<h2>Fitting events {escape(name)}</h2>",
                    f"<p>{escape(', '.join(g['events']))}.</p>",
                    _counts(g),
                    f"<p>The comparison has {g['cells']} term, rate and "
                    f"fraction combinations. Both arms omit the same "
                    f"{g['skipped']} by the pre-fit bounds. The control reuses its "
                    "archived fits. The new arm fits the remaining combinations. "
                    f"It enforces {len(g['obligations'])} endpoint conditions across "
                    "the fitting events. Multiple fractions can yield fits of the "
                    "same equation family.</p>",
                    _comparison_table(g),
                    _next_losses(g, results["arms"]["constrained"]),
                    _ceiling_report(root, name, g),
                    "<h3>Strongest reversal preserving earlier successes</h3>",
                    _contrast(root, name, g, data, summary["target"], summary["unit"]),
                    _recovery(
                        root,
                        control,
                        name,
                        g,
                        results["arms"],
                        data,
                        summary,
                    ),
                ]
            )
        parts.extend(
            [
                "<h2>Selection and confirmation</h2>"
                "<p>Four separate training events select a forecast. Four others "
                "score it after selection. The second rotation swaps these groups. "
                "These comparisons use public training observations only.</p>",
                _forecasts(root, summary, data),
                "<footer><a href='plan.json'>Experiment plan</a>"
                "<a href='choice.json'>Sealed choices</a>"
                "<a href='summary.json'>Results</a></footer>",
            ]
        )
    else:
        parts.append(f"<p>{escape(summary.get('reason', summary['status']))}</p>")
    parts.append("</body></html>")
    (root / "REPORT.html").write_text("".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "control"):
        parser.add_argument("--" + name, required=True, type=Path)
    render(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
