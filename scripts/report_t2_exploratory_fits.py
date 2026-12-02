"""Report autonomous T2 forecasts under alternative budgets for exploratory fits."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_t2_conditional_insulin_fit import EXAMPLES
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.report_t2_peak_recovery_fit import STYLE, format_peaks
from scripts.report_t2_witness_revision import mean, pass_count
from scripts.t2_meal_revision_fits import MEAL

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-exploratory-fits-v1"
LABELS = {
    "screened": "Screen alone",
    "exploratory": "Reserved exploration",
    "ranked": "Profile rank",
    "unary": "Saturation alternatives",
    "two_hypotheses": "Two T2 hypotheses",
}
FEATURES = {
    "peak_pass": "Peak count and times",
    "height_pass": "Peak heights",
    "joint_timing": "Glucose and insulin timing",
    "first_profile": "First-meal profile",
    "recovery_pass": "Final level and recovery",
    "peak_recovery_pass": "Joint peak and recovery",
}
JOINT_CHECKS = ("peak_pass", "height_pass", "joint_timing", "recovery_pass")
FORMS = {
    "parent": "Frozen parent",
    "linear": "Refitted parent",
    "saturate:glucose": "Saturating glucose",
    "saturate:meal": "Saturating meal",
    "gate:meal:glucose": "Glucose modulates meal",
    "gate:glucose:meal": "Meal modulates glucose",
}


def read(root: Path) -> tuple[dict, dict, dict]:
    """Link forecast scores to the exact policy choices that preceded assessment."""
    plan, choices, summary = [
        sealed_read(root / f"{k}.json") for k in ("plan", "choices", "summary")
    ]
    ledger = sealed_read(root / "allocations.json")
    if (
        choices["allocations"] != ledger["artifact_sha256"]
        or ledger["plan"] != plan["artifact_sha256"]
        or summary["plan"] != plan["artifact_sha256"]
        or choices["plan"] != plan["artifact_sha256"]
        or summary["choices"] != choices["artifact_sha256"]
        or any(summary[k] for k in ("test_accessed", "official_validation_accessed"))
        or set(summary["policies"]) != set(LABELS)
        or choices["decisions"].keys() != plan["panels"].keys()
        or ledger["folds"].keys() != choices["decisions"].keys()
    ):
        raise ValueError("Expected the sealed training-only allocation comparison")
    decisions, seen = {}, set()
    for f, digest in choices["decisions"].items():
        d = sealed_read(root / "decisions" / f"{f}.json")
        assess, fit, select = (
            set(d[k]) for k in ("assessment_ids", "fit_ids", "selection_ids")
        )
        if (
            d["artifact_sha256"] != digest
            or d["fold"] != f
            or d["plan"] != plan["artifact_sha256"]
            or d["allocation_digest"] != choices["allocations"]
            or d["allocations"] != ledger["folds"][f]["allocations"]
            or any(d[k] != v for k, v in plan["panels"][f].items())
            or set(d["choices"]) != set(LABELS)
            or assess & (seen | fit | select)
            or fit & select
            or any(summary["events"][i]["fold"] != f for i in assess)
        ):
            raise ValueError("Omitted schedule or frozen fold decision mismatch")
        decisions[f] = d
        seen.update(assess)
    if not seen or seen != set(summary["events"]) or seen != set(summary["groups"]):
        raise ValueError("Incomplete coverage of scheduled omissions")
    return plan, decisions, summary


def paired_scores(decisions, summary, policy, group="all", *, fine=False):
    """Return one baseline and one policy score for the same event in its own fold."""
    rows = {}
    for i, event in summary["events"].items():
        if group != "all" and summary["groups"][i] != group:
            continue
        choice = decisions[event["fold"]]["choices"]
        scores = event["fine_scores" if fine else "scores"]
        rows[i] = tuple(scores[choice[k]["chosen"]] for k in ("screened", policy))
    return rows


def transitions(pairs, key):
    """Count gains and regressions on event pairs with both feature verdicts."""
    n = same = gain = loss = 0
    for b, c in pairs:
        x, y = b[key], c[key]
        if (x is None) != (y is None):
            raise ValueError("Timings must have the same observed applicability")
        if x is None:
            continue
        n += 1
        same += x == y
        gain += y and not x
        loss += x and not y
    return {"gained": gain, "lost": loss, "same": same, "assessed": n}


def metric_table(decisions, summary):
    out = []
    for group, title in (("meal_only", "Meal only"), ("all", "All")):
        for arm in summary["policies"]:
            pairs = paired_scores(decisions, summary, arm, group)
            values = [v[1] for v in pairs.values()]
            out.append(
                [title, LABELS[arm], len(values)]
                + [mean(v["target_nmse"][k] for v in values) for k in ("Gp", "I", "U")]
                + [
                    mean(v["full_nmse"] for v in values),
                    pass_count(v["peak_recovery_pass"] for v in values),
                ]
            )
    return _table(
        [
            "Schedules",
            "Fit allocation",
            "Events",
            "Gₚ NMSE",
            "I NMSE",
            "U NMSE",
            "Three-target NMSE",
            "Joint passes",
        ],
        out,
    )


def changes_table(decisions, summary):
    pairs = list(paired_scores(decisions, summary, "exploratory", "meal_only").values())
    rows = []
    for key, label in FEATURES.items():
        c = transitions(pairs, key)
        rows.append(
            [
                label,
                pass_count(x[key] for x, _ in pairs),
                pass_count(x[key] for _, x in pairs),
                c["gained"],
                c["lost"],
            ]
        )
    return _table(
        ["Meal feature", "Screen alone", "Reserved exploration", "Gained", "Lost"], rows
    )


def near_misses(rows):
    """Group three-of-four schedules by their single unfulfilled joint criterion."""
    gaps = {}
    for i, score in rows.items():
        if any(score[k] is None for k in JOINT_CHECKS):
            continue
        missed = [k for k in JOINT_CHECKS if not score[k]]
        if len(missed) == 1:
            gaps.setdefault(missed[0], []).append(i)
    return gaps


def schedule_changes(decisions, summary):
    paired = paired_scores(decisions, summary, "exploratory", "meal_only")
    closest = near_misses({i: b for i, (_, b) in paired.items()})
    rows = []
    for i, (a, b) in paired.items():
        d = decisions[summary["events"][i]["fold"]]
        name = d["choices"]["exploratory"]["chosen"]
        if name == d["choices"]["screened"]["chosen"]:
            continue
        rows.append(
            [
                i,
                form(name),
                f"{b['full_nmse'] - a['full_nmse']:+.5f}",
                ", ".join(FEATURES[k] for k in FEATURES if b[k] and not a[k]) or "—",
                ", ".join(FEATURES[k] for k in FEATURES if a[k] and not b[k]) or "—",
                f"{a['late_change_error']:+.1f} → {b['late_change_error']:+.1f}",
            ]
        )
    n = sum(len(v) for v in closest.values())
    applicable = sum(
        all(b[k] is not None for k in JOINT_CHECKS) for _, b in paired.values()
    )
    text = (
        f"<p>{n}/{applicable} meal-only schedules under reserved exploration passed "
        "three of the four component checks. Joint acceptance requires all four.</p>"
    )
    if closest:
        text += _table(
            ["One remaining check", "Schedules"],
            [[FEATURES[k], ", ".join(v)] for k, v in closest.items()],
        )
    return (
        text
        + "<details><summary>Omitted meals whose selected equation changed</summary>"
        + _table(
            [
                "Schedule",
                "Exploratory equation",
                "Change in mean NMSE",
                "Gained",
                "Lost",
                "Final-hour change error (pmol/L)",
            ],
            rows,
        )
        + "</details>"
    )


def form(name):
    return FORMS.get(name, name)


def fold_table(decisions, summary):
    rows = []
    for f, d in decisions.items():
        for arm in summary["policies"]:
            name = d["choices"][arm]["chosen"]
            budget = d["costs"][arm]
            ids = d["assessment_ids"]
            omitted = [summary["events"][i]["scores"][name] for i in ids]
            rows.append(
                [
                    f,
                    LABELS[arm],
                    ", ".join(form(k) for k in d["allocations"][arm]) or "None",
                    form(name),
                    budget["nfev"],
                    budget["fit_ceiling"],
                    f"{d['selection'][name]['curve_loss']:.5f}",
                    mean(item["full_nmse"] for item in omitted),
                    pass_count(item["peak_recovery_pass"] for item in omitted),
                ]
            )
    return _table(
        [
            "Fold",
            "Policy",
            "Nonlinear alternatives fitted",
            "Chosen",
            "Fit calls",
            "Fit ceiling",
            "Selection NMSE",
            "Omitted NMSE",
            "Omitted joint passes",
        ],
        rows,
    )


def plots(root, decisions, summary):
    """Show observed and chosen insulin, grouping policies with identical forecasts."""
    fig = Figure(figsize=(10.4, 6.0), layout="constrained")
    axes = fig.subplots(2, 2)
    styles = ("--", "-.", ":", "--", "-.")
    palette = ("#75537e", "#007566", "#995b21", "#4a63ac", "#985364")
    review = []
    for col, (i, title) in enumerate(EXAMPLES.items()):
        event = summary["events"][i]
        curve = sealed_read(root / "curves" / f"{i}.json")
        if curve["choices"] != summary["choices"]:
            raise ValueError("Plotted forecast no longer matches the frozen choices")
        t, obs = (np.asarray(x) for x in (curve["time"], curve["observed"]["I"]))
        preds = curve["predicted"]
        meal = curve["inputs"][MEAL]
        choices = decisions[event["fold"]]["choices"]
        names = list(dict.fromkeys(choices[p]["chosen"] for p in summary["policies"]))
        review.append(
            [
                i,
                "Observed",
                format_peaks(
                    event["observed"]["peaks"], event["observed"]["peak_heights"]
                ),
                f"{obs[-1]:.1f}",
                "—",
                "—",
                f"{event['observed']['lag_min']:+.0f}",
            ]
        )
        for n in names:
            sc = event["scores"][n]
            review.append(
                [
                    i,
                    form(n),
                    format_peaks(sc["peaks"], sc["peak_heights"]),
                    f"{preds[n]['I'][-1]:.1f}",
                    f"{sc['end_level_error']:+.1f}",
                    f"{sc['late_change_error']:+.1f}",
                    f"{sc['lag_min']:+.0f}" if sc["lag_min"] is not None else "—",
                ]
            )
        for k, ax in enumerate(axes[:, col]):
            peak_t = event["observed"]["peaks"]
            mask = (
                ((t >= min(peak_t) - 20) & (t <= max(peak_t) + 20))
                if k
                else np.ones(t.shape, bool)
            )
            for a, b in meal_intervals(t, meal):
                if b >= t[mask][0] and a <= t[mask][-1]:
                    ax.axvspan(max(a, t[mask][0]), min(b, t[mask][-1]), color="#e3eade")
            ax.plot(
                t[mask], obs[mask], color="#223345", linewidth=2.4, label="Observed"
            )
            for j, n in enumerate(names):
                y = np.asarray(preds[n]["I"])
                if y.shape != t.shape or not np.isfinite(y).all():
                    raise ValueError("Split-meal forecast has an invalid series")
                ax.plot(
                    t[mask],
                    y[mask],
                    styles[j],
                    linewidth=1.8,
                    color=palette[j],
                    label=form(n),
                )
            if not k:
                ax.set_title(f"{title} · {i}", loc="left")
                ax.legend(frameon=False, fontsize=8)
            else:
                ax.set_xlabel("Time (min)")
            if not col:
                ax.set_ylabel("Insulin (pmol/L)")
            ax.grid(axis="y", alpha=0.2)
    fig.savefig(root / "omitted-split-meals.png", dpi=150)
    return (
        '<figure><img src="omitted-split-meals.png" alt="Observed and forecast insulin '
        'on both omitted split meals"><figcaption>Whole schedule above and observed '
        "peak window below. Shading marks meal delivery. Policies selecting the same "
        "equation share a line.</figcaption></figure>"
        + _table(
            [
                "Schedule",
                "Equation",
                "Peak minutes (height in pmol/L)",
                "Final insulin",
                "Final error",
                "Final-hour change error",
                "Insulin minus glucose peak time (min)",
            ],
            review,
        )
    )


def render(root: Path) -> Path:
    _, dec, summary = read(root)
    meals = paired_scores(dec, summary, "exploratory", "meal_only")
    joint = [
        pass_count(v[i]["peak_recovery_pass"] for v in meals.values()) for i in (0, 1)
    ]
    nmse = [mean(v[i]["full_nmse"] for v in meals.values()) for i in (0, 1)]
    changed = sum(
        d["choices"]["exploratory"]["chosen"] != d["choices"]["screened"]["chosen"]
        for d in dec.values()
    )
    fine = sum(
        d["choices"][arm]["chosen"] != d["fine_choices"][arm]["chosen"]
        for arm in summary["policies"]
        for d in dec.values()
    )
    total = len(dec) * len(summary["policies"])
    nmeals = len(meals)
    costs = []
    for arm in summary["policies"]:
        rows = [d["costs"][arm] for d in dec.values()]
        chosen = Counter(form(d["choices"][arm]["chosen"]) for d in dec.values())
        costs.append(
            [
                LABELS[arm],
                sum(r["nonlinear_fits"] for r in rows),
                sum(r["nfev"] for r in rows),
                sum(r["fit_ceiling"] for r in rows),
                ", ".join(f"{k} ({v})" for k, v in sorted(chosen.items())),
            ]
        )
    text = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Exploratory fits on T2-easy</title>"
        f"<style>{STYLE}</style><main><h1>Exploratory fits on T2-easy</h1>"
        f"<p>Reserved fits changed the equation in {changed}/{len(dec)} folds. "
        f"On {nmeals} omitted meal-only schedules the screen alone passed the joint "
        f"peak and recovery criteria on <strong>{joint[0]}</strong>, and reserved "
        f"exploration passed on <strong>{joint[1]}</strong>. Three-target NMSE was "
        f"{nmse[0]} and {nmse[1]}, respectively.</p>"
        "<h2>Autonomous forecasts</h2><p>Each schedule was omitted from fitting "
        "and selection once. NMSE is normalized with fitting-event variances and "
        "averaged equally over events. Joint success requires the number, timing "
        "and heights of prominent insulin peaks, the glucose and insulin peak times "
        "and their lag, and insulin recovery through the last hour.</p>"
        + metric_table(dec, summary)
        + "<h2>Which meal features changed?</h2>"
        + changes_table(dec, summary)
        + schedule_changes(dec, summary)
        + "<h2>Two split meals</h2>"
        + plots(root, dec, summary)
        + "<h2>Which fits earned their cost?</h2>"
        "<p>The earlier screen assesses a few coefficients with the rest fixed. "
        "All policies retain the frozen parent and its matched linear refit. "
        "The two T2 hypotheses were chosen after an earlier investigation of the "
        "split meals. A generic exploration rule can allocate the same number "
        "of fits across other declared drives.</p>"
        + _table(
            [
                "Policy",
                "Nonlinear fits",
                "Fit evaluations",
                "Evaluation ceiling",
                "Selections",
            ],
            costs,
        )
        + "<details><summary>Allocations and results for each fold</summary>"
        + fold_table(dec, summary)
        + "</details>"
        f"<p>Fourfold finer integration changed {fine}/{total} selection decisions. "
        f"{len(summary['grid_changed_checks'])} omitted event-equation pairs changed "
        "an assessed feature verdict.</p>"
        "<h2>Scope of the evidence</h2><p>The policy design drew on previous "
        "selection results. All omitted schedules belong to the public training set. "
        "The receipts record the policy decisions before these forecasts were scored. "
        "Official validation and test remained closed for this experiment.</p>"
        '<p><a href="plan.json">Frozen plan</a> · '
        '<a href="allocations.json">Fit allocations</a> · '
        '<a href="choices.json">Locked choices</a> · '
        '<a href="summary.json">Per-event scores</a></p>'
        "</main></html>"
    )
    path = root / "REPORT.html"
    path.write_text(text)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(render(args.output))
