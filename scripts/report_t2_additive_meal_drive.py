"""Render the matched first-meal insulin and fasting comparisons."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.report_t2_paired_peak_delays import number
from scripts.t2_meal_revision_fits import MEAL

DEFAULT = Path(__file__).resolve().parents[1] / "output/t2-additive-meal-drive-v1"
MODELS = {
    f"{family}_{mode}": f"{family.capitalize()} · {label}"
    for family in ("absorption", "secretion")
    for mode, label in (("gated", "original"), ("additive", "revised"))
}
EXAMPLES = {
    "train_001": "30 g single meal",
    "train_010": "30 g followed by 60 g",
    "train_009": "45 g followed by 45 g",
}
STYLES = [("#141d26", "-"), ("#916234", "--"), ("#006972", "-.")]


def _curves(root: Path, result: dict) -> dict:
    """Read only public training curves and cross-check each omitted forecast."""
    scores = result["omitted"]
    ids = set(scores["absorption_gated"]["all"]["event_nmse"])
    if not ids or any(set(scores[a]["all"]["event_nmse"]) != ids for a in MODELS):
        raise ValueError("Omitted event rosters differ")
    if result["official_validation_accessed"] or result["test_accessed"]:
        raise ValueError("Expected training-only evidence")
    curves = {}
    for i in sorted(ids):
        if not i.startswith("train_") or Path(i).name != i:
            raise ValueError("Expected a public training event ID")
        r = sealed_read(root / "curves" / "omitted" / f"{i}.json")
        value, meta = r["value"], r["inputs"]
        if (
            meta["choices"] != result["choices"]
            or i != meta["event"]
            or meta["fold"] != value["fold"]
            or i not in result["decisions"][value["fold"]]["assessment_ids"]
            or any(
                value["metrics"][a]["nmse"] != scores[a]["all"]["event_nmse"][i]
                for a in MODELS
            )
        ):
            raise ValueError(f"Omitted forecast identity differs for {i}")
        curves[i] = value
    return curves


def plot_profiles(path: Path, curves: dict, target: str) -> None:
    """Compare original and revised equations on the same three meal schedules."""
    fig = Figure(figsize=(12.5, 5.8), constrained_layout=True)
    axes = fig.subplots(2, 3, sharex="col", sharey="row")
    for j, (event, title) in enumerate(EXAMPLES.items()):
        c = curves[event]
        for k, family in enumerate(("absorption", "secretion")):
            ax, time = axes[k, j], c["time"]
            arms = (family + "_gated", family + "_additive")
            first, revised = (c["metrics"][a]["first_meal"] for a in arms)
            ax.axvspan(first["onset"], first["end"], color="#ebf1ed", lw=0)
            for t0, t1 in meal_intervals(time, c["inputs"][MEAL]):
                ax.axvspan(t0, t1, color="#c6d2ae", alpha=0.85, lw=0)
            for z, (col, style) in zip(
                (c["observed"], *[c["predictions"][a] for a in arms]),
                STYLES,
                strict=True,
            ):
                ax.plot(time, z[target], color=col, ls=style, lw=1.7)
            if k == 0:
                ax.set_title(title + "\n" + event, loc="left", size=11)
            if target == "I":
                vals = [
                    first["observed_rise"],
                    first["predicted_rise"],
                    revised["predicted_rise"],
                ]
                ax.text(
                    0.99,
                    0.93,
                    "First rise\n" + " / ".join(f"{x:.0f}" for x in vals),
                    va="top",
                    ha="right",
                    transform=ax.transAxes,
                    fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                )
            if j == 0:
                unit = "Insulin (pmol/L)" if target == "I" else "Plasma glucose (mg/kg)"
                ax.set_ylabel(f"{family.capitalize()} delay\n{unit}")
            if k == 1:
                ax.set_xlabel("Minutes")
            ax.grid(axis="y", alpha=0.2)
    fig.legend(
        [Line2D([], [], color=c, ls=s) for c, s in STYLES],
        ["Observed", "Original", "Revised"],
        loc="outside upper center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(path, dpi=150)


def _outcomes(results: dict) -> str:
    rows = []
    for a, name in MODELS.items():
        group = results[a]["meal_only"]
        p, first = group["paired_peaks"], group["first_meal"]
        all_checks = p["all_checks_and_timing"]
        rows.append(
            [
                name,
                number(group["nmse"], 4),
                number(group["target_nmse"]["I"], 4),
                f"{first['matched']}/{first['applicable']}",
                number(first["mae"]),
                f"{p['all_within_10']}/{p['applicable']}",
                f"{all_checks}/{p['applicable']}",
            ]
        )
    return _table(
        [
            "Meal-only schedules",
            "Mean NMSE",
            "Insulin NMSE",
            "First rise in tolerance",
            "First-rise MAE (pmol/L)",
            "Joint timing in tolerance",
            "Prior checklist + timing",
        ],
        rows,
    )


def _coverage(results: dict) -> str:
    """Summarize all public event types, including the single mixed intervention."""
    rows = []
    for a, label in MODELS.items():
        for group, name in (("all", "All schedules"), ("infusion", "Meal + infusion")):
            g = results[a][group]
            q = g["target_nmse"]
            rows.append(
                [
                    label,
                    name,
                    g["event_count"],
                    number(g["nmse"], 4),
                    *[number(q[t], 4) for t in ("Gp", "I", "U")],
                ]
            )
    return _table(
        [
            "Model",
            "Schedules",
            "N",
            "Mean NMSE",
            "Glucose NMSE",
            "Insulin NMSE",
            "Disposal NMSE",
        ],
        rows,
    )


def _doses(results: dict) -> str:
    groups = {a: results[a]["meal_only"]["first_meal"]["by_first_dose"] for a in MODELS}
    rows = []
    for dose in sorted(groups["absorption_gated"], key=float):
        scores = [groups[a][dose] for a in MODELS]
        rows.append(
            [
                f"{dose} g",
                *[
                    f"{s['matched']}/{s['applicable']} · {number(s['mae'])}"
                    for s in scores
                ],
            ]
        )
    return _table(["First dose", *MODELS.values()], rows)


def _fasting(results: dict, curves: dict) -> str:
    rows = []
    for a, label in MODELS.items():
        g = results[a]["all"]["fasting"]
        rows.append(
            [
                label,
                g["event_count"],
                number(g["insulin_rmse"], 2),
                number(g["last_hour_insulin_rmse"], 2),
                number(g["end_level_mae"], 2),
                ", ".join(g["last_hour_rmse_failures"]) or "None",
            ]
        )
    summary = _table(
        [
            "Model",
            "Fasting events",
            "Insulin RMSE",
            "Final-hour RMSE",
            "Final level MAE",
            "Final-hour RMSE above 5",
        ],
        rows,
    )
    detail = []
    for i, c in curves.items():
        if c["metrics"]["absorption_gated"]["fasting"] is None:
            continue
        detail.append(
            [
                i,
                number(c["observed"]["I"][-1], 1),
                *[
                    number(c["metrics"][a]["fasting"]["end_signed_error"], 2)
                    for a in MODELS
                ],
            ]
        )
    return (
        summary
        + "<details><summary>Final insulin errors for each fasting event</summary>"
        "<p>Positive values mean the forecast ends above the observed insulin.</p>"
        + _table(["Event", "Observed final insulin", *MODELS.values()], detail)
        + "</details>"
    )


def _decisions(result: dict, root: Path) -> str:
    rows, links = [], []
    for fold, decision in sorted(result["decisions"].items()):
        if fold == "full":
            continue
        for a, name in MODELS.items():
            selected = decision["selection"][a]["all"]
            gate = decision["eligibility"][a]
            p, m, f = (
                selected["paired_peaks"],
                selected["first_meal"],
                selected["fasting"],
            )
            rows.append(
                [
                    fold,
                    name,
                    f"{m['matched']}/{m['applicable']}",
                    f"{p['all_within_10']}/{p['applicable']}",
                    f"{len(selected['complete_with_peaks'])}/{selected['meal_events']}",
                    ", ".join(gate["guard_failures"]) or "None",
                    ", ".join(f["last_hour_rmse_failures"])
                    or ("None" if f["event_count"] else "No fasting event"),
                    "Yes" if gate["all_criteria"] else "No",
                ]
            )
            path = root / "fits" / fold / f"{a}.json"
            if sealed_read(path)["artifact_sha256"] != decision["endpoints"][a]:
                raise ValueError(f"Fitted equation identity differs for {fold}/{a}")
            links.append(
                f'<a href="{escape(path.relative_to(root).as_posix())}">'
                f"{escape(fold)} {escape(name)}</a>"
            )
    return (
        _table(
            [
                "Fold",
                "Model",
                "First rise",
                "Joint timing",
                "Insulin checklist",
                "Target NMSE guard failures",
                "Fasting failures",
                "Eligible",
            ],
            rows,
        )
        + "<details><summary>Fitted equations and parameters by fold</summary><p>"
        + " · ".join(links)
        + "</p></details>"
    )


def _all_events(curves: dict) -> str:
    rows = []
    for i, c in curves.items():
        f = c["metrics"]["absorption_gated"]["first_meal"]
        if f is None:
            continue
        rows.append(
            [
                i,
                c["fold"],
                number(f["dose_g"], 0),
                f"{f['onset']:g} to {f['end']:g}",
                number(f["observed_rise"]),
                number(f["tolerance"]),
                *[
                    number(c["metrics"][a]["first_meal"]["predicted_rise"])
                    for a in MODELS
                ],
            ]
        )
    return _table(
        [
            "Event",
            "Fold",
            "First dose (g)",
            "Window (min)",
            "Observed rise",
            "Tolerance",
            *MODELS.values(),
        ],
        rows,
    )


def _timing_detail(curve: dict) -> str:
    """Separate the single 30 g insulin amplitude from its timing and phase."""
    p = curve["metrics"]["absorption_gated"]["paired_peaks"]["observed"]
    rows = [
        [
            "Observed",
            number(p["I"]["time_min"], 0),
            number(p["Gp"]["time_min"], 0),
            number(p["lag_min"], 0),
        ]
    ]
    for arm, name in MODELS.items():
        f = curve["metrics"][arm]["paired_peaks"]["forecast"]
        rows.append(
            [
                name,
                number(f["I"]["time_min"], 0),
                number(f["Gp"]["time_min"], 0),
                number(f["lag_min"], 0),
            ]
        )
    return _table(
        [
            "30 g single meal",
            "Insulin peak (min)",
            "Glucose peak (min)",
            "Insulin minus glucose peak time (min)",
        ],
        rows,
    )


def _audit_detail(root: Path, result: dict, curve: dict) -> str:
    """Show the effect of the equation edit at the archived coefficients."""
    path = root / "drive-audit.json"
    if not path.is_file():
        return ""
    audit = sealed_read(path)
    if audit["summary"] != result["artifact_sha256"]:
        raise ValueError("Fixed-coefficient audit belongs to a different forecast")
    records = audit["edit_at_archived_coefficients"][curve["fold"]]
    rows = []
    for family in ("absorption", "secretion"):
        meal = records[family]["train_001"]["first_meal"]
        grid = audit["integration_grid"][family + "_additive"]["train_001"]
        term = grid["basal_meal_term_at_refitted_coefficients"]
        rows.append(
            [
                family.capitalize(),
                number(meal["gated"]["predicted_rise"]),
                number(meal["additive"]["predicted_rise"]),
                number(term["rise_without_term"]),
                number(term["rise_with_term"]),
            ]
        )
    switches = sum(
        bool(v["changed_checks"])
        for events in audit["integration_grid"].values()
        for v in events.values()
    )
    selection_fold = next(
        fold
        for fold, d in result["decisions"].items()
        if "train_001" in d["selection_ids"]
    )
    changes = []
    for family in ("absorption", "secretion"):
        old = audit["edit_at_archived_coefficients"][selection_fold][family]
        first = old["train_001"]["first_meal"]
        changes.append(
            f"{family} from {first['gated']['predicted_rise']:.2f} "
            f"to {first['additive']['predicted_rise']:.2f} pmol/L"
        )
    return (
        "<h2>How much of the rise came from the equation change?</h2>"
        f"<p>The original flat response occurred in {selection_fold}, which used the "
        "single 30 g meal for selection. At those fixed coefficients, changing the "
        "equation raised the first response: " + " and ".join(changes) + ".</p>"
        f"<p>The table uses {curve['fold']}, where the same 30 g meal was omitted. "
        "The first two columns hold the archived "
        "peak-order fit fixed and change only the insulin equation. The last two "
        "hold the revised fit fixed and remove or restore the meal term on the "
        "fasting branch. All entries are first rises in pmol/L.</p>"
        + _table(
            [
                "Hypothesis",
                "Archived, original",
                "Archived, revised",
                "Refitted, term removed",
                "Refitted, term restored",
            ],
            rows,
        )
        + f"<p>Across four models and 16 omitted schedules, quadrupling the "
        f"integration substeps changed a recorded check in {switches} forecasts. "
        '<a href="drive-audit.json">Fixed-coefficient and integration audit</a></p>'
    )


def render(root: Path = DEFAULT) -> Path:
    """Write an HTML report and figures after the omitted forecasts have been sealed."""
    result = sealed_read(root / "summary.json")
    curves = _curves(root, result)
    plan = sealed_read(root / "plan.json")
    if result["plan"] != plan["artifact_sha256"]:
        raise ValueError("Forecasts and fitting plan differ")
    budget = plan["fit_budget_per_endpoint"]
    s = result["omitted"]
    single, split = (curves[i] for i in ("train_001", "train_010"))
    for target in ("I", "Gp"):
        plot_profiles(root / f"omitted-{target}.png", curves, target)
    leading = []
    for family in ("absorption", "secretion"):
        old, new = (
            s[f"{family}_{mode}"]["meal_only"]["first_meal"]
            for mode in ("gated", "additive")
        )
        n = old["by_first_dose"]["30"]["applicable"]
        leading.append(
            f"For {family} delay, the mean absolute error in first rise on the {n} "
            "small meals went from "
            f"{number(old['by_first_dose']['30']['mae'])} to "
            f"{number(new['by_first_dose']['30']['mae'])} pmol/L."
        )
    intro = " ".join(leading)
    audit = _audit_detail(root, result, curves["train_001"])
    retained = sum(bool(d["retained"]) for d in result["decisions"].values())
    folds = len(result["decisions"])
    path = root / "REPORT.html"
    detail = _decisions(result, root)
    path.write_text(
        f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>First-meal
insulin response</title>
<style>
body{{margin:2rem auto;
padding:0 1.2rem;
max-width:1120px;
color:#17242a;
font:16px/1.52 system-ui,sans-serif}}
h1,h2{{line-height:1.14}}
h2{{margin-top:2.3rem}}
p{{max-width:88ch}}
img{{width:100%;
height:auto}}
figcaption,summary{{font-size:.93rem}}
figure{{margin:1.2rem 0}}
table{{border-collapse:collapse;
font-size:.88rem;
width:100%}}
td,th{{padding:.45rem;
text-align:left;
border-bottom:1px solid #d0d9d7;
white-space:nowrap}}
th{{background:#eaf0ed}}
.scroll{{overflow-x:auto;
margin:.8rem 0}}
details{{margin:1.2rem 0}}
summary{{cursor:pointer}}
a{{color:#006572}}
</style>
<h1>First-meal insulin response in two small models</h1><p>{intro}
On the single 30 g meal, both revised rises fell within tolerance, but both
predicted insulin peaked before glucose. The measured insulin peak followed
glucose by 30 minutes. A model met all selection criteria in {retained} of
{folds} folds.</p>
<p>Each hypothesis has five dynamic states and 18 fitted coefficients. In the
original insulin equation the production drive is max(B, H), where B is the fasting
drive and H is the stimulated drive. The revision uses max(B + J, H). When H stays
below B, a small meal can now raise insulin through J. In the absorption model J
scales the delayed appearance state. In the secretion model it scales the meal
appearance before the secretion delay. The delayed stimulus still contributes through
H. Both models share the meal gain between terms. With identical coefficients, the
equations agree throughout a zero-meal schedule.</p>
<h2>Forecasts on omitted training schedules</h2><p>Four folds each use eight events
to fit, four for selection and four for assessment. Each of the 16 public training
schedules appears once in assessment. The small-meal cases informed the revision in a
previous experiment, so this comparison measures improvement on known schedules.
Both drives within each hypothesis used the same starting coefficients, objective
and limit of {budget} evaluations per fit. Official validation and test data stayed
sealed.</p>
{_outcomes(s)}
<p>These are the ten meal schedules without infusion. Mean NMSE averages normalized
errors for glucose, insulin and disposal. Joint timing requires both dominant peaks
and their signed separation to be within 10 minutes. The previous insulin checklist
also evaluates amplitude, final level, recovery and secondary peaks. The new
first-rise score measures the maximum insulin increase from meal onset through the
earliest of the next meal, 120 minutes or the observation endpoint. A forecast passes
within 5 pmol/L or 10% of the observed rise, whichever is larger.</p>
<details><summary>Errors across all 16 schedules and on the meal with infused
insulin</summary>{_coverage(s)}
<p>The fitting events for the fold that omitted the infused meal all had zero
insulin infusion. Those events leave the infusion gain undetermined. Its error
therefore has a different interpretation from meal-only errors.</p></details>
<h2>Insulin by meal size and schedule</h2><figure><img src="omitted-I.png"
alt="Observed insulin compared with original and revised forecasts on three fixed
schedules"><figcaption>Numbers give the observed, original and revised first rises in
pmol/L. Pale shading marks the first-rise window. Darker shading shows when meal
input is positive. Both 30 g schedules and the early split 45 g meal are
shown.</figcaption></figure>
<p>The two 30 g schedules have the same meal and infused-insulin inputs through
minute 120, and nearly identical measured insulin up to that point. The single
meal is omitted in {escape(single["fold"])}, and the split meal in
{escape(split["fold"])}. Their different predicted first rises measure sensitivity
to which events supplied the fitted coefficients.</p>
{_timing_detail(curves["train_001"])}
{audit}
{_doses(s)}<p>Each cell gives the number of first rises within tolerance followed by
the mean absolute error in pmol/L.</p>
<details><summary>First-rise measurements for every meal, including the meal with
infusion</summary>{_all_events(curves)}</details>
<details><summary>Glucose trajectories on the same three
schedules</summary><figure><img src="omitted-Gp.png" alt="Observed glucose, original
and revised forecasts by hypothesis and schedule"></figure></details>
<h2>Fasting insulin</h2><p>These five events contain neither meal nor infused
insulin. Errors are in pmol/L. The final-hour threshold is 5 pmol/L for each event.
Changes in fasting predictions can arise from refitting the shared
coefficients.</p>{_fasting(s, curves)}
<h2>Which models qualified on selection events?</h2>
<p>The decision requires all applicable first rises, the prior insulin checklist and
all joint peak timings to pass, and each of the three target NMSEs to stay within
10% of the archived parent. A fold also needs a fasting selection event to verify
its final-hour insulin guard.</p>{detail}
<p><a href="plan.json">Experiment plan</a> · <a href="choices.json">Frozen
fold decisions</a> · <a href="summary.json">Scores</a></p></html>""",
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(render(parser.parse_args().root))
