"""Report ODE revisions and the independent sensor control."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_t2_conditional_insulin_fit import EXAMPLES
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.report_t2_peak_recovery_fit import STYLE, format_peaks
from scripts.t2_meal_revision_fits import MEAL
from scripts.t2_meal_shape_audit import (
    ABSOLUTE_INSULIN,
    PROMINENCE,
    RISE_FRACTION,
    TIMING_MIN,
)

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-witness-revision-v1"
ARMS = {
    "parent": "Frozen parent",
    "linear": "Linear refit",
    "fixed": "Fixed family",
    "expanded": "Expandable family",
}
COLORS = {
    "parent": "#674b7a",
    "linear": "#a25715",
    "fixed": "#406992",
    "expanded": "#007b6f",
}
STYLES = {"parent": ":", "linear": "--", "fixed": "-.", "expanded": "--"}


def read_run(root: Path) -> tuple:
    """Bind fold decisions and every omitted event to their sealed, disjoint panels."""
    plan, choices, summary = (
        sealed_read(root / f"{name}.json") for name in ("plan", "choices", "summary")
    )
    if (
        choices["plan"] != plan["artifact_sha256"]
        or summary["choices"] != choices["artifact_sha256"]
        or summary["protocol"] != plan["protocol"]
        or any(
            summary[k] or plan[k]
            for k in ("test_accessed", "official_validation_accessed")
        )
    ):
        raise ValueError("Archived experiment lacks matching training-only provenance")
    folds, seen = {}, set()
    if set(choices["decisions"]) != set(plan["panels"]):
        raise ValueError("Missing fold receipts")
    for fold, panel in plan["panels"].items():
        d = sealed_read(root / "decisions" / f"{fold}.json")
        n = sealed_read(root / "nominations" / f"{fold}.json")
        fit, sel, assess = (
            set(panel[k]) for k in ("fit_ids", "selection_ids", "assessment_ids")
        )
        if (
            d["artifact_sha256"] != choices["decisions"][fold]
            or d["plan"] != choices["plan"]
            or d["fold"] != fold
            or any(d[k] != v for k, v in panel.items())
            or d["nomination"] != n["artifact_sha256"]
            or set(n["value"]["fit_ids"]) != fit
            or fit & sel
            or assess & (fit | sel | seen)
            or any(summary["events"][i]["fold"] != fold for i in assess)
        ):
            raise ValueError("Fold evidence or event partition differs from the plan")
        seen |= assess
        folds[fold] = (d, n["value"])
    if seen != set(summary["groups"]) or seen != set(summary["events"]):
        raise ValueError("Omitted events are missing or duplicated")
    return plan, folds, summary


def chosen(d: dict, arm: str, grid: str = "primary") -> str:
    return d["decisions"][grid][arm]["chosen"] if arm in ("fixed", "expanded") else arm


def pass_count(values) -> str:
    observed = [v for v in values if v is not None]
    return f"{sum(observed)}/{len(observed)}" if observed else "—"


def mean(values) -> str:
    vals = [v for v in values if v is not None]
    return f"{np.mean(vals):.5f}" if vals else "—"


def omitted(folds, summary, group, arm):
    return [
        event["scores"][chosen(folds[event["fold"]][0], arm)]
        for i, event in summary["events"].items()
        if group == "all" or summary["groups"][i] == group
    ]


def assessment_tables(folds, summary) -> str:
    scores, protected = [], []
    for group, label in (("meal_only", "Meal only"), ("all", "All")):
        for arm, title in ARMS.items():
            rows = omitted(folds, summary, group, arm)
            scores.append(
                [
                    label,
                    title,
                    len(rows),
                    *[
                        mean(v["target_nmse"][k] for v in rows)
                        for k in ("Gp", "I", "U")
                    ],
                    mean(v["full_nmse"] for v in rows),
                    pass_count(v["peak_recovery_pass"] for v in rows),
                    mean(v["witness"]["loss"] if v["witness"] else None for v in rows),
                ]
            )
            protected.append(
                [
                    label,
                    title,
                    *[
                        pass_count(v[k] for v in rows)
                        for k in (
                            "peak_pass",
                            "height_pass",
                            "joint_timing",
                            "first_profile",
                            "recovery_pass",
                        )
                    ],
                    *[
                        pass_count(v["checks"].get(k) for v in rows)
                        for k in ("rise", "endpoint", "late_change")
                    ],
                    pass_count(
                        v["fasting"]["last_hour_insulin_rmse"] <= ABSOLUTE_INSULIN
                        if v["fasting"]
                        else None
                        for v in rows
                    ),
                ]
            )
    return (
        _table(
            [
                "Schedules",
                "Policy",
                "Events",
                "Gₚ NMSE",
                "I NMSE",
                "U NMSE",
                "Mean NMSE",
                "Joint passes",
                "Peak discrepancy",
            ],
            scores,
        )
        + "<details><summary>Previous acceptance checks and their assessed "
        "denominators</summary>"
        + _table(
            [
                "Schedules",
                "Policy",
                "Peak times",
                "Heights",
                "Gₚ and I timing",
                "First meal profile",
                "Recovery",
                "Rise",
                "Endpoint",
                "Late change",
                "Fasting",
            ],
            protected,
        )
        + "</details>"
    )


def fold_tables(plan, folds, summary):
    compact, evidence, decisions = [], [], []
    for f, (d, n) in folds.items():
        fixed, exp = (chosen(d, k) for k in ("fixed", "expanded"))
        fine = [chosen(d, k, "fine") for k in ("fixed", "expanded")]
        parts = (d["fit_ids"], d["selection_ids"], d["assessment_ids"])
        compact.append(
            [
                f,
                "/".join(str(len(p)) for p in parts),
                sum(not v["passed"] for v in n["triggers"].values()),
                len(n["generated"]),
                ", ".join(n["supported"]) or "None",
                fixed,
                exp,
                "Same" if fine == [fixed, exp] else " / ".join(fine),
                n["screen_evaluations"],
                sum(m["nfev"] for m in d["fits"].values()),
            ]
        )
        for name in n["generated"]:
            v = n["candidates"][name]
            s = v["support"]
            evidence.append(
                [
                    f,
                    name,
                    f"{s['wins']} / {s['ties']} / {s['losses']}",
                    f"{s['mean_reduction']:+.4f}",
                    " → ".join(map(str, v["guard_losses"])),
                    "Yes" if v["supported"] else "No",
                    "Yes" if name in n["selected"] else "No",
                ]
            )
        for k in dict.fromkeys(["parent", *d["arms"]["fixed"], *d["arms"]["expanded"]]):
            a = d["evidence"]["primary"][k]
            reason = next(
                (
                    d["decisions"]["primary"][p]["reasons"][k]
                    for p in ("expanded", "fixed")
                    if k in d["decisions"]["primary"][p]["reasons"]
                ),
                "",
            )
            fit = d["fits"].get(k)
            delta = a["curve_loss"] - d["evidence"]["primary"]["parent"]["curve_loss"]
            decisions.append(
                [
                    f,
                    k,
                    "Archived" if fit is None else f"{fit['nfev']} ({fit['status']})",
                    mean([a["witness_loss"]]),
                    mean([a["curve_loss"]]),
                    f"{delta:+.2e}",
                    "Yes" if a["legacy"]["qualified"] else "No",
                    reason,
                ]
            )
    changed = summary["grid_changed_checks"]
    details = ", ".join(f"{k} ({', '.join(v)})" for k, v in changed.items()) or "None"
    return (
        _table(
            [
                "Fold",
                "Fit / select / omit",
                "Meal witnesses failed on fit",
                "Edits generated",
                "Supported fit edits",
                "Fixed choice",
                "Expanded choice",
                "Choices on finer grid",
                "Grid profile evaluations",
                "Fit evaluations",
            ],
            compact,
        )
        + "<p>Each promoted equation and the linear refit had a ceiling of "
        f"{plan['budget_per_fit']:,} simulator evaluations. "
        "The policies reuse identical fits when their choices overlap. Grid profile "
        "evaluations precede those fits.</p>"
        + "<details><summary>Profiles, selection evidence and numerical "
        "stability</summary>"
        + "<p>Win, tie and loss counts compare omitted fitting-event peak discrepancy "
        "under the edited equation "
        "and its zero-strength control. The two guard-loss counts compare the same "
        "profiles. "
        "Selection scores below come from separate whole schedules.</p>"
        + _table(
            [
                "Fold",
                "Generated edit",
                "Win / tie / loss",
                "Mean loss reduction",
                "Guard losses",
                "Supported",
                "Expanded shortlist",
            ],
            evidence,
        )
        + _table(
            [
                "Fold",
                "Candidate",
                "Fit evaluations",
                "Selection peak discrepancy",
                "Selection mean NMSE",
                "Change from parent",
                "Full selection criteria",
                "Selection decision",
            ],
            decisions,
        )
        + "<p>Omitted-event criteria that changed at four times the integration "
        "resolution, across every evaluated fit. " + escape(details) + ".</p></details>"
    )


def screen_audit(root: Path, plan: dict, summary: dict) -> str:
    path = root / "screen-audit.json"
    if not path.exists():
        return ""
    audit = sealed_read(path)
    if (
        audit["plan"] != plan["artifact_sha256"]
        or audit["choices"] != summary["choices"]
        or audit["omitted_events_scored"]
        or audit["official_validation_accessed"]
        or audit["test_accessed"]
    ):
        raise ValueError(
            "Screen audit requires the same choices and untouched assessment"
        )
    fits = [v for d in audit["folds"].values() for v in d["fits"].values()]
    evaluations = sum(v["nfev"] for v in fits)
    linear = sum(abs(v["strength"]) < 1e-6 for v in fits)
    rows = []
    for fold, d in audit["folds"].items():
        primary = d["selection"]["primary"]
        fine = d["selection"]["fine"]["decisions"]["parent"]["missed"]
        parent = primary["scores"]["parent"]
        for k in primary["decisions"]["parent"]["missed"]:
            new = primary["scores"][k]
            rows.append(
                [
                    fold,
                    k,
                    f"{parent['witness_loss']:.3f} → {new['witness_loss']:.3f}",
                    f"{parent['curve_loss']:.5f} → {new['curve_loss']:.5f}",
                    "Yes" if k in fine else "No",
                    "Yes" if new["legacy"]["qualified"] else "No",
                ]
            )
    return (
        "<h2>What did the initial screen miss?</h2>"
        f"<p>The separate audit fitted {audit['screened_out']} excluded fold-equation "
        f"combinations on their fitting events. Of these, {len(rows)} improved "
        "the evidence on the four selection schedules in their fold and preserved "
        "every previously passing check. The original forecast choices stayed "
        f"locked. The refits used {evaluations:,} simulator evaluations and "
        f"{linear}/{len(fits)} returned a shape coefficient below 10⁻⁶ in absolute "
        "value. These alternatives have no omitted-schedule score.</p>"
        + _table(
            [
                "Fold",
                "Candidate",
                "Peak discrepancy",
                "Mean NMSE",
                "Retained on finer grid",
                "Full selection criteria",
            ],
            rows,
        )
        + '<p><a href="screen-audit.json">Selection-only audit</a></p>'
    )


def split_curves(root, folds, summary):
    fig = Figure(figsize=(10.3, 5.9), layout="constrained")
    axes = fig.subplots(2, len(EXAMPLES), squeeze=False)
    rows = []
    for col, (i, label) in enumerate(EXAMPLES.items()):
        event = summary["events"][i]
        d = folds[event["fold"]][0]
        curve = sealed_read(root / "curves" / f"{i}.json")
        if curve["event"] != i or curve["choices"] != summary["choices"]:
            raise ValueError("Split-meal curves no longer match the frozen decisions")
        t = np.asarray(curve["time"])
        truth = np.asarray(curve["observed"]["I"])
        obs = event["observed"]
        rows.append(
            [
                i,
                "Observed",
                format_peaks(obs["peaks"], obs["peak_heights"]),
                f"{obs['end_level']:.1f}",
                "—",
            ]
        )
        groups = []
        for arm in ARMS:
            key = chosen(d, arm)
            y = np.asarray(curve["predicted"][key]["I"])
            if y.shape != truth.shape or not np.isfinite(y).all():
                raise ValueError("Invalid split-event insulin curve")
            same = next(
                (g for g in groups if np.allclose(y, g[0], rtol=0.0, atol=1e-4)), None
            )
            if same is None:
                groups.append((y, [arm], key))
            else:
                same[1].append(arm)
        for idx, ax in enumerate(axes[:, col]):
            peaks = obs["peaks"]
            mask = (
                np.ones(len(t), dtype=bool)
                if idx == 0 or not peaks
                else (t >= min(peaks) - 25) & (t <= max(peaks) + 25)
            )
            for start, end in meal_intervals(t, curve["inputs"][MEAL]):
                if end >= t[mask][0] and start <= t[mask][-1]:
                    ax.axvspan(
                        max(t[mask][0], start),
                        min(t[mask][-1], end),
                        color="#e4eade",
                        lw=0,
                    )
            ax.plot(t[mask], truth[mask], color="#202c36", lw=2.5, label="Observed")
            for y, arms, key in groups:
                name = " / ".join(a.capitalize() for a in arms)
                color = arms[-1]
                ax.plot(
                    t[mask],
                    y[mask],
                    color=COLORS[color],
                    ls=STYLES[color],
                    lw=1.8,
                    label=name,
                )
                if idx == 0:
                    score = event["scores"][key]
                    rows.append(
                        [
                            i,
                            name,
                            format_peaks(score["peaks"], score["peak_heights"]),
                            f"{y[-1]:.1f}",
                            f"{score['end_level_error']:+.1f}",
                        ]
                    )
            if idx == 0:
                ax.set_title(f"{label} · {i}", loc="left")
                ax.legend(fontsize=8, frameon=False)
            else:
                ax.set_xlabel("Time (min)")
            if col == 0:
                ax.set_ylabel("Insulin (pmol/L)")
            ax.grid(axis="y", alpha=0.2)
    fig.savefig(root / "split-meals.png", dpi=150)
    return (
        '<figure><img src="split-meals.png" alt="Observed and simulated insulin on '
        'two omitted split-meal schedules">'
        "<figcaption>Whole schedules above and the observed peak window below. Pale "
        "bands show meal delivery. "
        "Forecasts within 0.0001 pmol/L share a line.</figcaption></figure>"
        + _table(
            [
                "Event",
                "Curve",
                "Peak minutes (height in pmol/L)",
                "Final insulin",
                "Final error",
            ],
            rows,
        )
    )


def transfer_table(root: Path) -> str:
    path = root / "transfer.json"
    if not path.exists():
        return ""
    r = sealed_read(path)["summary"]
    labels = {
        "gate_a": "Second input attenuates first",
        "gate_b": "First input attenuates second",
        "linear": "Linear truth",
        "aliased": "Identical input histories",
        "hidden_gate": "Delayed hidden modifier",
    }
    out = []
    for name, label in labels.items():
        v = r[name]
        out.append(
            [
                label,
                f"{v['expanded_seeds']}/{v['seeds']}",
                v["held_events"],
                *[
                    f"{v['arms'][k]['joint_passes']}/{v['held_events']} "
                    f"({v['arms'][k]['nmse']:.5f})"
                    for k in ("linear", "restricted", "expanded")
                ],
                v["tied_choices"],
                f"{v['restricted_gain_fits_total']} / {v['gain_fits_total']}",
            ]
        )
    return (
        "<h2>Independent synthetic sensor</h2><p>Fresh input pulses drive two "
        "successive filters. Their time constants are supplied and only the second "
        "state is observed. Each choice was sealed before scoring new forcing "
        "schedules. Entries give joint peak-and-recovery passes and mean forecast "
        "NMSE in parentheses.</p>"
        + "<p>The input draws are paired across laws. Only the forcing for each "
        "law's held schedules is independent of that law's fit and selection "
        "schedules.</p>"
        + _table(
            [
                "Generating law",
                "Expanded / seeds",
                "Held events",
                "Linear",
                "Saturation only",
                "Expandable",
                "Tied seeds",
                "Gain fits fixed / expandable",
            ],
            out,
        )
        + "<p>The delayed modifier introduces an additional hidden response time "
        "beyond the available edits. The identical-input case measures whether "
        "different source assignments can be distinguished. <a "
        'href="transfer.json">Sensor results</a></p>'
    )


def capacity_table(root: Path) -> str:
    path = root / "split-capacity.json"
    if not path.exists():
        return ""
    cap = sealed_read(path)
    if not cap["measured_glucose_supplied"] or cap["selection_or_omitted_events_used"]:
        raise ValueError("Expected a direct-fit diagnostic using measured glucose")
    rows = []
    for name, native, fine in [
        ("Frozen capacity diagnostic parent", cap["parent"], cap["parent_fine"]),
        *((k, v["native"], v["fine"]) for k, v in cap["best"].items()),
    ]:
        prominence = fine["extra_prominence_under_guards"]
        rows.append(
            [
                name,
                "Yes" if native["joint_pass"] else "No",
                "Yes" if fine["joint_pass"] else "No",
                "Other safeguard failed" if prominence is None else f"{prominence:.2f}",
                pass_count(v["first_profile_pass"] for v in fine["metrics"].values()),
            ]
        )
    passed = [k for k, v in cap["best"].items() if v["fine"]["joint_pass"]]
    direct_result = (
        (
            "Equations passing all direct-fit checks on the finer grid include "
            + ", ".join(map(escape, passed))
            + "."
        )
        if passed
        else "No equation passed all direct-fit checks on the finer grid."
    )
    first_profile = pass_count(
        v["first_profile_pass"]
        for k in passed
        for v in cap["best"][k]["fine"]["metrics"].values()
    )
    figure = (
        (
            '<figure><img src="split-capacity.png" alt="Split-meal insulin under '
            'measured glucose"><figcaption>Each insulin equation '
            "is fitted to the two displayed events. The lower panels show the final "
            "hour. Among the equations passing peak and recovery, the earlier "
            f"first-meal response profile passed on {first_profile} fitted "
            "equation-schedule pairs.</figcaption>"
            "</figure>"
        )
        if (root / "split-capacity.png").exists()
        else ""
    )
    return (
        "<h2>Can these equations fit the split meals directly?</h2>"
        "<p>The diagnostic calibrates on the two split meals and supplies their "
        "measured glucose. It evaluates the attainable insulin peak number, "
        "timing and height, glucose-insulin lag, and late recovery on those same "
        "two events. It starts from a previously optimized split-meal solution "
        f"and allows {cap['physical_evaluations_per_arm_seed']:,} evaluations "
        f"per equation for each of {len(cap['seeds'])} fitting seeds. "
        "The forecast experiment starts from its own autonomous parent. "
        + direct_result
        + " The final column scores the earlier first-meal response profile "
        "separately from this peak-and-recovery diagnostic.</p>"
        + figure
        + _table(
            [
                "Insulin equation",
                "Direct fit",
                "Four times finer grid",
                "Largest unwanted prominence (pmol/L)",
                "Earlier first-meal profile",
            ],
            rows,
        )
        + '<p><a href="split-capacity.json">Direct-fit forecasts and '
        "coefficients</a></p>"
    )


def render(root: Path) -> Path:
    plan, folds, summary = read_run(root)
    meal = omitted(folds, summary, "meal_only", "expanded")
    parent = omitted(folds, summary, "meal_only", "parent")
    counts = Counter(summary["groups"].values())
    profiles = sum(len(n["generated"]) for _, n in folds.values())
    promoted = sum(len(n["selected"]) for _, n in folds.values())
    kept = sum(chosen(d, "expanded") == "parent" for d, _ in folds.values())
    meal_pass = pass_count(v["peak_recovery_pass"] for v in meal)
    parent_pass = pass_count(v["peak_recovery_pass"] for v in parent)
    html = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width, initial-scale=1">'
        "<title>Peak-directed equation revision</title><style>"
        + STYLE
        + "</style><main><h1>Peak-directed equation revision</h1>"
        + "<p>The expandable family passed the joint insulin peak and recovery "
        f"criteria on <strong>{meal_pass} assessed omitted meal-only "
        f"schedules</strong>. The frozen parent passed {parent_pass}. "
        + f"The comparison covers {len(summary['events'])} public training schedules, "
        f"including {counts['meal_only']} meal-only schedules. "
        + f"The controller promoted {promoted}/{profiles} fold-equation profiles "
        f"and retained the frozen parent in {kept}/{len(folds)} folds. "
        + "Official validation and test stayed closed.</p><h2>Omitted-schedule "
        "forecasts</h2>"
        + "<p>Each schedule was omitted once. Target NMSE uses its fold's fitting-set "
        "variance and each event has equal weight. The joint criterion requires the "
        "prominent peak count, times and heights, glucose and insulin timing, and "
        "final recovery to pass. A dash denotes no assessable event.</p>"
        + assessment_tables(folds, summary)
        + f"<p>Peak prominence is {PROMINENCE:g} pmol/L and timing tolerance is "
        f"{TIMING_MIN:g} minutes. The height tolerance is the larger of "
        f"{ABSOLUTE_INSULIN:g} pmol/L and {100 * RISE_FRACTION:g}% of the observed "
        "postmeal rise. Final insulin and its change over the last hour must each be "
        f"within {ABSOLUTE_INSULIN:g} pmol/L.</p>"
        + capacity_table(root)
        + "<h2>Split meals omitted during autonomous forecasting</h2>"
        + split_curves(root, folds, summary)
        + "<h2>What the controller did</h2><p>The frozen and refitted linear models "
        "keep both additive insulin drives. "
        + "The algorithm generates saturation of a nonnegative driver x as x/(1+bx). "
        "If supported fit profiles leave a target unresolved, it generates "
        "x[1+c·v/(1+v)] for ordered pairs of declared drivers. "
        + "Each edit adds one shape coefficient. Whole-event evidence determines "
        "which candidates advance. Selection events choose between them and the "
        "parent before omitted outcomes are scored.</p>"
        + fold_tables(plan, folds, summary)
        + screen_audit(root, plan, summary)
        + transfer_table(root)
    )
    html += (
        '<p><a href="plan.json">Frozen plan</a> · '
        '<a href="choices.json">Locked fold choices</a> · '
        '<a href="summary.json">Omitted-event results</a></p></main></html>'
    )
    path = root / "REPORT.html"
    path.write_text(html, encoding="utf8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    print(render(parser.parse_args().output))
