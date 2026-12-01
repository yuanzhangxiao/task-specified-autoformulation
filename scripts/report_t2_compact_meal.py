"""Audit compact T2 meal responses and the matched training infusion contrast."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import audit_t2_matched_infusion_contrast as infusion
from scripts import report_t2_meal_history_revision as base
from scripts import run_t2_compact_meal as trial

DEFAULT = trial.DEFAULT
CONTROLS = ("selected", "capacity_selected", "prior_selected", "guarded96")
NAMES = {
    **{n: f"{n[7:]} response terms" for n in trial.NAMES},
    "parent": "Parent",
    "fixed96": "Original 96-center fit",
    "guarded96": "96-center whole-curve fit",
    "capacity_selected": "Earlier capacity selection",
    "prior_selected": "Earlier whole-curve selection",
    "selected": "New selection",
}


def group_ids(curves: dict) -> dict[str, list]:
    """Separate independent units of evaluation by meal and infusion exposure."""
    groups: dict[str, list] = {
        k: [] for k in ("all", "meal_only", "infused", "fasting", "split")
    }
    for i, c in sorted(curves.items()):
        intervals = base.meal_intervals(c["time"], c["inputs"][base.MEAL])
        infused = np.any(c["inputs"][base.INFUSION])
        groups["all"].append(i)
        groups[
            "infused" if infused else "meal_only" if intervals else "fasting"
        ].append(i)
        if len(intervals) > 1:
            groups["split"].append(i)
    return groups


def event_failures(e: dict) -> list[str]:
    """List failed insulin traits, treating absent meal tests as inapplicable."""
    if not e["meal_count"]:
        return []
    failures = [base.shape.CHECKS[k] for k, ok in e["checks"].items() if not ok]
    if not e["all_prominent_peaks"] and "split_peaks" not in e["checks"]:
        failures.append("Prominent peaks")
    return failures


def audit_role(curves: dict, saved: dict) -> dict:
    """Replay archived curves to verify every per-event checklist, error and peak."""
    groups = group_ids(curves)
    metrics = {}
    for arm, result in saved.items():
        events = {}
        for i, c in curves.items():
            row = {"time": c["time"], "inputs": c["inputs"], "targets": c["observed"]}
            events[i] = trial.measure(row, c["predictions"][arm], c["variances"])
            if events[i] != result["events"][i]:
                raise ValueError(f"Cannot reproduce stored event metrics for {arm} {i}")
        metrics[arm] = {
            g: trial.aggregate({i: events[i] for i in ids})
            for g, ids in groups.items()
            if ids
        }
        if metrics[arm]["all"] != result["metrics"] or metrics[arm].get(
            "meal_only"
        ) != result.get("meal_only"):
            raise ValueError("Registered cohort metrics differ from archived forecasts")
    return metrics


def pct(metric: dict) -> str:
    """Format the count of evaluated meal schedules matching all insulin traits."""
    return (
        f"{len(metric['complete_with_peaks'])}/{metric['meal_events']}"
        if metric["meal_events"]
        else "—"
    )


def families_table(summary: dict, metrics: dict) -> str:
    rows = []
    for name in (
        *trial.OPTIONS,
        "fixed96",
        "capacity_selected",
        "prior_selected",
        "selected",
    ):
        f, a = (metrics[role][name] for role in ("full", "assessment"))
        count = summary["folds"]["full"]["complexity"].get(name)
        if name == "selected":
            row = summary["folds"]["full"]
            count = row["complexity"][row[name]]
        rows.append(
            [
                NAMES[name],
                count if count is not None else "See earlier fit",
                pct(f["all"]),
                f"{f['all']['nmse']:.5f}",
                pct(a["all"]),
                f"{a['all']['nmse']:.5f}",
                pct(a["meal_only"]),
                f"{a['meal_only']['nmse']:.5f}",
                f"{a['infused']['nmse']:.4f}",
            ]
        )
    return base._table(
        [
            "Family or selection policy",
            "Additional response coefficients (full fit)",
            "Full 11",
            "Full NMSE",
            "Omitted 11",
            "Omitted NMSE (16)",
            "Meal only (10)",
            "Meal-only NMSE",
            "Infusion NMSE (1)",
        ],
        rows,
    )


def minutes(times: list) -> str:
    """Render a list of measured or forecast peak times."""
    return ", ".join(f"{t:g}" for t in times) or "—"


def outcomes_table(s: dict, role: str, curves: dict) -> str:
    """Show each actual failure, with the matched prior policy as comparator."""
    rows = []
    for i, c in curves.items():
        e, ref = (s[role][n]["events"][i] for n in ("selected", "capacity_selected"))
        dose = np.trapezoid(c["inputs"][base.MEAL], c["time"])
        failures = ", ".join(event_failures(e)) if e["meal_count"] else "No meal"
        peaks = e.get("prominent_peaks", {})

        rows.append(
            [
                i,
                f"{dose:g}",
                NAMES[c["selected"]],
                failures or "All pass",
                minutes(peaks.get("observed", [])),
                minutes(peaks.get("forecast", [])),
                base._number(e["rise_error"], 1),
                base._number(e["late_change_error"], 1),
                base._number(e["end_level_error"], 1),
                f"{e['nmse']:.5f}",
                f"{ref['nmse']:.5f}",
            ]
        )
    return base._table(
        [
            "Training event",
            "Meal (g)",
            "Used model",
            "Unmatched feature",
            "Measured peaks (min)",
            "Predicted peaks (min)",
            "Rise error",
            "Last-hour change error",
            "End error",
            "NMSE",
            "Earlier capacity NMSE",
        ],
        rows,
    )


def render_plots(curves: dict, evidence: dict, root: Path) -> None:
    """Plot each omitted meal and the fitted training contrast."""
    meal_ids = [k for k, c in curves.items() if np.any(c["inputs"][base.MEAL])]
    fig = Figure(figsize=(12, 2.65 * ((len(meal_ids) + 2) // 3)), layout="constrained")
    axes = fig.subplots((len(meal_ids) + 2) // 3, 3, squeeze=False)
    for ax, i in zip(axes.flat, meal_ids, strict=False):
        c = curves[i]
        t = c["time"]
        ax.plot(t, c["observed"]["I"], color="#1d252b", lw=2.2, label="Observed")
        for arm, style, color in (
            ("capacity_selected", "--", "#825597"),
            ("selected", "-", "#007d78"),
        ):
            ax.plot(
                t,
                c["predictions"][arm]["I"],
                style,
                color=color,
                lw=1.5,
                label=NAMES[arm],
            )
        for a, b in base.meal_intervals(t, c["inputs"][base.MEAL]):
            ax.axvspan(a, b, alpha=0.16, color="#d6a200")
        dose = np.trapezoid(c["inputs"][base.MEAL], t)
        suffix = " + infusion" if np.any(c["inputs"][base.INFUSION]) else ""
        ax.set_title(f"{i} · {dose:g} g{suffix}", size=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    for ax in list(axes.flat)[len(meal_ids) :]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="outside upper center", frameon=False)
    fig.supxlabel("Minutes")
    fig.supylabel("Plasma insulin (pmol/L)")
    fig.savefig(root / "omitted-meals.png", dpi=145)
    fig = Figure(figsize=(8, 3.3), layout="constrained")
    ax = fig.subplots()
    t = np.asarray(evidence["series_time"])
    for y, label, color, style in (
        (evidence["measured"], "Measured", "#1d252b", "-"),
        (evidence["old"]["contrast"], "Original gain", "#825597", "--"),
        (evidence["gain_fit"]["contrast"], "Recalibrated gain", "#007d78", "-"),
    ):
        ax.plot(t, y, style, label=label, color=color, lw=1.8)
    ax.axhline(0, lw=0.6, color="#929b9b")
    ax.legend(frameon=False, ncols=3)
    ax.set(xlabel="Minutes", ylabel="Insulin difference (pmol/L)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "matched-infusion.png", dpi=145)


def contrast_section(e: dict) -> str:
    o, n = (e[k] for k in ("old", "gain_fit"))
    data = base._table(
        ["On training events", "Original gain", "Recalibrated gain"],
        [
            ["Standardized infusion gain", f"{o['gain']:.6f}", f"{n['gain']:.6f}"],
            [
                f"Insulin difference at minute {e['at_minute']:g} "
                f"(observed +{e['observed_max']:.2f} pmol/L)",
                f"{o['at_max_contrast']:+.2f}",
                f"{n['at_max_contrast']:+.2f}",
            ],
            [
                "Insulin difference RMSE after infusion onset (pmol/L)",
                f"{o['contrast_rmse']:.3f}",
                f"{n['contrast_rmse']:.3f}",
            ],
            [
                "Complete insulin checks, including all peaks",
                f"{len(o['strict_meals'])}/11",
                f"{len(n['strict_meals'])}/11",
            ],
            [
                "Mean NMSE, 3 targets and 16 events",
                f"{o['metrics']['nmse']:.8f}",
                f"{n['metrics']['nmse']:.8f}",
            ],
        ],
    )
    v = e["support"]["largest_cumulative_dose_pmol_per_kg"]
    return f"""<h2>What the intervention data still teach us</h2>
<p>On the preceding full 96-center whole-curve fit, train_003 and train_015 have
identical
90 g meal schedules and equal initial observations and covariates. Only train_015
receives
administered insulin. Each rollout uses its own subsequent supplied inputs, including
tissue glucose and EGP, which can differ after time zero. We fitted the existing
infusion
gain to the difference between their observed insulin curves after infusion onset and
held every other coefficient fixed. The other fifteen events' predictions changed by
{e["uninfused_max_change"]:g} across all three targets.</p>{data}
<img class="contrast" src="matched-infusion.png" alt="Measured and predicted insulin
differences between the two matched 90 g training events">
<p>This calibration reuses the single available infusion schedule. It demonstrates a
residual the training data could identify even after all eleven meal checklists passed.
For a concrete ambiguity, let A(t) be cumulative administered dose (dA/dt=u, A(0)=0).
The largest training dose is {v:g} pmol/kg. Adding c·max(A-{v:g},0) to insulin's
derivative gives exactly the same trajectories for every training event for any c.
At a greater cumulative dose these models may disagree. Additional structural
assumptions or another dose schedule would distinguish them.</p>"""


def refit_table(sources: dict) -> str:
    """Recompute the stricter count in matched eight- versus twelve-event refits."""
    entries = []
    for name, (origin, experiments) in sources.items():
        stats = origin["metrics"]
        for arm, label in experiments.items():
            m = stats[arm]["meal_only"]
            complete = sum(
                infusion.peak_list_matches(origin["events"][arm][i])
                for i in m["all_meal_checks_matched"]
            )
            entries.append(
                [
                    f"{name} — {label}",
                    f"{len(m['all_meal_checks_matched'])}/10",
                    f"{complete}/10",
                    f"{m['nmse']:.5f}",
                    f"{m['peak_time_mae_min']:.1f}",
                    f"{m['rise_mae']:.2f}",
                ]
            )
    return base._table(
        [
            "Frozen family",
            "Earlier checklist",
            "All peaks + checklist",
            "Meal-only NMSE",
            "Peak time MAE (min)",
            "Rise MAE (pmol/L)",
        ],
        entries,
    )


def pruning_section(root: Path) -> str:
    """Compare direct deletions from the incumbent with fresh compact fits."""
    src = root.parent / "t2-meal-incumbent-pruning-20261201" / "summary.json"
    if not src.exists():
        return ""
    p = sealed_read(src)
    f = p["folds"]["full"]
    m = p["full"]["metrics"]
    omitted = p["assessment"]["meal_only"]
    full = sealed_read(src.parent / "decisions/full.json")["value"]
    before = full["trace"][-1]["fit"]
    smaller = full["trace"][max(0, f["selected"] - 1)]["fit"]
    rows = [
        [k, v["source_size"], v["selected"], v["status"].replace("_", " ")]
        for k, v in sorted(p["folds"].items())
    ]
    table = base._table(["Panel", "Original centers", "Retained", "Criteria"], rows)
    return f"""<h2>Can we simplify the existing 96-center model?</h2>
<p>On fitting events, we ranked centers by the change in insulin and disposal
predictions when each center alone was removed. We evaluated all 97 nested
prefixes from empty to complete, preserving the remaining coefficients. A passing
subset had to preserve all previously matched features on fitting and selection
schedules, protect all three targets relative to the parent and keep the
fitting-set maximum insulin error within the incumbent's bound. Each center has
two fitted response coefficients. The search covers this deletion order.</p>
<p>Full-data selection retained {f["selected"]} centers ({2 * f["selected"]} response
coefficients) and matched {pct(m)} meals. The maximum pointwise training insulin
error was {m["max_insulin_error"]:.2f} pmol/L. At one fewer center the
corresponding error was {smaller["max_insulin_error"]:.2f}. Overall training
NMSE changed from {before["nmse"]:.6f} to {m["nmse"]:.6f}.
The individually selected folds
matched {pct(omitted)} on ten omitted meal-only schedules and averaged
{omitted["nmse"]:.5f} NMSE. A fallback retained the original fit.</p>{table}
<p><a href="../t2-meal-incumbent-pruning-20261201/summary.json">Pruning results and
fold-specific retained center counts</a></p>"""


def calibrated_pruning(root: Path) -> str:
    """Read the qualified endpoint and show the effect on the compact final law."""
    folder = root.parent / "t2-meal-incumbent-pruning-20261201" / "gain-fit"
    if not (folder / "infusion-contrast.json").exists():
        return ""
    e = sealed_read(folder / "infusion-contrast.json")
    q = e["qualification"]
    if not q["passed"]:
        raise ValueError("Calibrated pruned model lost initial protections")
    model = sealed_read(folder / "calibrated-model.json")
    if model["evidence"] != e["artifact_sha256"]:
        raise ValueError("Calibrated endpoint differs from the contrast evidence")
    orig, revised = e["old"], e["gain_fit"]
    return f"""<h3>Matched gain in the pruned endpoint</h3>
<p>Repeating the same one-parameter fit after pruning to {e["identity"]["centers"]}
centers changed the gain from {orig["gain"]:.6f} to {revised["gain"]:.6f}.
At minute {e["at_minute"]:g} this changed the predicted increase from
{orig["at_max_contrast"]:.2f} to {revised["at_max_contrast"]:.2f} pmol/L, against
{e["observed_max"]:.2f} measured. The post-onset difference RMSE fell from
{orig["contrast_rmse"]:.3f} to {revised["contrast_rmse"]:.3f} pmol/L. All
{len(q["strict_meals"])} meal checks passed, every target stayed nonnegative
on the sampled training grid, and the largest insulin error remained
{q["max_insulin_error"]:.2f} pmol/L. Whole-training NMSE moved from
{orig["metrics"]["nmse"]:.7f} to {revised["metrics"]["nmse"]:.7f}. The other 15
trajectories were identical. This endpoint incorporates one observed infusion.</p>
<p><a href="../t2-meal-incumbent-pruning-20261201/gain-fit/calibrated-model.json">
Sealed calibrated endpoint</a> ·
<a href="../t2-meal-incumbent-pruning-20261201/gain-fit/infusion-contrast.json">
Training predictions, fitted gain and qualifications</a></p>"""


def report(root: Path) -> Path:
    """Verify the experiment, generate two scientific figures, and write the report."""
    summary = sealed_read(root / "summary.json")
    e = sealed_read(root / "infusion-contrast.json")
    if any(summary[k] for k in ("official_validation_accessed", "test_accessed")):
        raise ValueError("Expected training-only experiment")
    curves = {r: base.load_curves(root, summary, r) for r in base.ROLES}
    metrics = {r: audit_role(curves[r], summary[r]) for r in base.ROLES}
    full, omitted = metrics["full"], metrics["assessment"]
    chosen = summary["folds"]["full"]["selected"]
    smaller = [
        n
        for n in trial.OPTIONS
        if len(full[n]["all"]["complete_with_peaks"]) == full[n]["all"]["meal_events"]
    ]
    smallest = (
        min(smaller, key=lambda n: summary["folds"]["full"]["complexity"][n])
        if smaller
        else None
    )
    fixed_pass = [
        NAMES[n]
        for n in trial.OPTIONS
        if len(omitted[n]["all"]["complete_with_peaks"])
        == omitted[n]["all"]["meal_events"]
    ]
    group_rows = []
    for group, label in (
        ("all", "All schedules"),
        ("meal_only", "Meal only"),
        ("infused", "Meal + infusion"),
        ("split", "Split meal"),
        ("fasting", "No meal or infusion"),
    ):
        for arm in ("selected", "capacity_selected", "guarded96"):
            m = omitted[arm][group]
            group_rows.append(
                [
                    label,
                    NAMES[arm],
                    m["events"],
                    pct(m),
                    f"{m['nmse']:.5f}",
                    *[f"{m['target_nmse'][k]:.5f}" for k in base.shape.TARGETS],
                    base._number(m["peak_time_mae_min"], 1),
                    base._number(m["rise_mae"], 1),
                ]
            )
    panel = base._table(
        [
            "Panel",
            "Chosen model",
            "Additional coefficients",
            "Selection outcome",
            "Omitted training events",
        ],
        [
            [
                k,
                NAMES[d["selected"]],
                d["complexity"][d["selected"]],
                d["selection_status"].replace("_", " "),
                ", ".join(d["assessment_ids"])
                if k != "full"
                else "Same 16 for fitting and selection",
            ]
            for k, d in sorted(summary["folds"].items())
        ],
    )
    render_plots(curves["assessment"], e, root)
    f, o, p, b = (
        full["selected"]["all"],
        omitted["selected"]["meal_only"],
        omitted["capacity_selected"]["meal_only"],
        omitted["guarded96"]["meal_only"],
    )
    count = summary["folds"]["full"]["complexity"][chosen]
    tolerances = base.shape
    group_table = base._table(
        [
            "Omitted training schedules",
            "Model",
            "Events",
            "Meals passing",
            "Mean NMSE",
            "Gp",
            "I",
            "U",
            "Peak timing MAE (min)",
            "Rise MAE (pmol/L)",
        ],
        group_rows,
    )
    regular = sealed_read(
        root.parent / "t2-meal-postselection-refit-20261201" / "summary.json"
    )
    sources = {
        "Earlier capacity policy": (
            regular,
            {
                "original8": "fit on 8",
                "weights12": "response weights refit on 12",
                "family12": "parent and response refit on 12",
            },
        )
    }
    compact_refit = root.parent / "t2-compact-meal-refit12-20261201" / "summary.json"
    if compact_refit.exists():
        compact = sealed_read(compact_refit)
        sources["New compact policy"] = (
            compact,
            {
                "chosen8": "fit on 8",
                "chosen12": "refit selected model on 12",
                "nominal12": "refit selected term budget on 12",
            },
        )
    small = full["compact48"]["all"]
    missed = [
        i
        for i, v in summary["full"]["compact48"]["events"].items()
        if v["meal_count"] and not v["complete_with_peaks"]
    ]
    fallbacks = [
        k
        for k, d in summary["folds"].items()
        if d["selected"] != "parent" and d["complexity"][d["selected"]] == 0
    ]
    common = sorted(
        set().union(*(omitted[n]["all"]["complete_with_peaks"] for n in trial.NAMES))
    )
    witness = curves["assessment"][infusion.INFUSED]
    tpeak = e["at_minute"]
    ip = int(np.where(np.asarray(witness["time"]) == tpeak)[0][0])
    pred_i = witness["predictions"]["selected"]["I"][ip]
    measured_i = witness["observed"]["I"][ip]
    prior_i = witness["predictions"]["capacity_selected"]["I"][ip]
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport"
content="width=device-width,initial-scale=1">
<title>Compact meal-response models</title>
<style>body{{color:#143738;
max-width:84rem;
margin:2rem auto;
padding:0 3%;
font:16px/1.55 system-ui}}
h1,h2{{line-height:1.2}}
h2{{margin-top:2.4rem}}
p{{max-width:93ch}}
.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;
width:100%;
font-size:.88rem}}
td,th{{text-align:left;
padding:.5em;
border-bottom:1px solid #cddbd8}}
th{{vertical-align:bottom;
background:#eaf3f1}}
tbody tr:nth-child(even){{background:#f8fbfa}}
img{{max-width:100%;
height:auto}}
img.contrast{{width:760px}}
details{{margin:1rem 0}}
summary{{cursor:pointer;
font-weight:600}}
</style><main>
<h1>Which meal response survives an omitted training schedule?</h1>
<p>The full-data selection chose <b>{NAMES[chosen]}</b> ({count} fitted response
coefficients beyond the parent).
It reproduced the registered insulin features and every prominent peak on {pct(f)}
meal events.
Among independently fitted alternatives, the smallest family to match every meal was
<b>{NAMES.get(smallest, "none")}</b>. Fixed families matching every meal across the
omitted schedules:
<b>{", ".join(fixed_pass) or "none"}</b>.</p>
<p>Pruning the incumbent directly preserved every full-data meal check with 87
centers (174 response coefficients), down from 96. The approach did not improve
the omitted meal-only forecasts. The direct deletion study appears below.</p>
<p>On the ten omitted meal-only events, new selection recovered every feature on
<b>{pct(o)}</b>
and scored <b>{o["nmse"]:.5f}</b> mean NMSE. Earlier capacity selection reached
{pct(p)} and {p["nmse"]:.5f}. The fixed 96-center whole-curve fit reached {pct(b)} and
{b["nmse"]:.5f}.</p>
<p>The 48-term fit used 96 response coefficients and matched {pct(small)} meals on all
training data. It missed {", ".join(missed)}. Its largest pointwise insulin error
was {small["max_insulin_error"]:.2f} pmol/L on {small["max_insulin_event"]}, against
{f["max_insulin_error"]:.2f} for the selected 96-center law. Across omitted
schedules, the union of strict passes from the five compact families was
{", ".join(common) or "empty"}. Even picking the best compact model after seeing each
omitted curve could only recover those meals. In {", ".join(fallbacks)} the selected
compact family returned the parent with zero added coefficients.</p>
<h2>Capacity and forecast error</h2>{families_table(summary, metrics)}
<p>Each rotation fits eight training events, selects on four others, and assesses four
omitted
events. Related schedules stay together. Model choices were locked before reading
omitted
scores. Reuse of these training events across method development limits extrapolation.
The
full-data replay fits and selects on all sixteen. NMSE gives equal weight to events and
three targets. Every model uses the same within-fold target variances. Lower is
better.</p>
<p>Candidate compact families select up to 4, 8, 12, 24 or 48 shared terms from causal
meal histories, supplied and model-derived state changes, and local response terms.
Each selected
term has one response weight per corrected target. Coefficient counts exclude the shared
parent and data-derived feature geometry. Full qualification also protects each
target's NMSE
and the largest pointwise insulin error on the fit set. A best-effort choice means the
selection rule found no candidate satisfying all of its criteria.</p>
{panel}
{pruning_section(root)}
<h2>Refit after family selection</h2>
<p>Once the family was chosen, the four selection events could also be used for
fitting. Each comparison still forecasts the same four omitted schedules in each
rotation, using the original scoring variances. The table pools the ten meal-only
forecasts. The earlier checklist tested secondary peaks on split meals. The
stricter column requires every prominent peak on every meal.</p>
{refit_table(sources)}
<p>Refitting the earlier capacity-selected parent and response improved mean NMSE
and peak timing on meal-only events. Mean rise error increased. Its train_004
forecast matches the dominant peak, but adds a prominent early peak.</p>
<h2>Where omitted forecasts fail</h2>{group_table}
<p>The split-meal rows are a subset of the meal-only group. Five untreated trajectories
contribute to overall NMSE. The one infusion schedule supplies a single independent
example of administered insulin. Insulin errors are in pmol/L. The main peak timing
tolerance is {tolerances.TIMING_MIN:g} min; the rise tolerance is the larger of
{tolerances.ABSOLUTE_INSULIN:g} pmol/L and {100 * tolerances.RISE_FRACTION:g}% of
measured rise.
End level and last-hour change must each be within {tolerances.ABSOLUTE_INSULIN:g}
pmol/L.
All peaks of prominence at least {tolerances.PROMINENCE:g} pmol/L must match in count
and timing.</p>
<img src="omitted-meals.png" alt="Observed and predicted insulin on the eleven omitted
training meal events">
<p>Gold bands mark the meal intervals. The purple line is the earlier capacity
selection,
the teal line the new selection. The panels use each event's own insulin scale.</p>
{outcomes_table(summary, "assessment", curves["assessment"])}
<details><summary>All-training replay by
event</summary>{outcomes_table(summary, "full", curves["full"])}</details>
<p>When the only infusion event was omitted, all twelve fitting and selection events
had zero infusion. At minute {tpeak:g} the new policy predicted {pred_i:.2f}
pmol/L, the earlier capacity policy predicted {prior_i:.2f}, and the observation
was {measured_i:.2f}. In those twelve events changing a gain multiplying infusion
leaves the fitting criterion unchanged.</p>
{contrast_section(e)}
{calibrated_pruning(root)}
<p><a href="summary.json">Sealed experiment and per-event errors</a> · <a
href="infusion-contrast.json">Matched contrast and gain</a>
· <a href="../t2-meal-postselection-refit-20261201/summary.json">Capacity refit</a>
· <a href="../t2-compact-meal-refit12-20261201/summary.json">Compact refit</a>
· <a href="../t2-meal-curve-guard-20261201/REPORT.html">Preceding whole-curve
experiment</a></p></main></html>"""
    dest = root / "REPORT.html"
    dest.write_text(html)
    sealed_write(
        root / "report-audit.json",
        {
            "summary": summary["artifact_sha256"],
            "contrast": e["artifact_sha256"],
            "smallest_full_meal_match": smallest,
            "fixed_omitted_meal_matches": fixed_pass,
            "training_only": True,
            "groups": metrics,
        },
    )
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEFAULT)
    args = cli.parse_args()
    infusion.run(args.root)
    print(report(args.root))
