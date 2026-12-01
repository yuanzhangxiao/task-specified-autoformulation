"""Replay small saved T2 meal models and select among the pulse-free alternatives."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_compact_meal as checklist
from scripts import run_t2_meal_history_revision as study
from scripts.refit_t2_compact_meal import aggregate_groups

DEFAULT = study.DEFAULT.parent / "t2-interpretable-meal-audit-v1"
FAMILIES = ("unaugmented", "parent", "transit")


LABELS = {
    "unaugmented": "Four-state parent without the initial pulse",
    "parent": "Archived parent with optional initial pulse",
    "transit": "Two parallel meal routes",
    "pulse_free_selected": "Pulse-free family chosen on selection events",
}


def choose(group_scores: dict, pulse: bool) -> str:
    """Select a pulse-free model by meal checklist, all-target NMSE, then size."""
    names = ("unaugmented",) if pulse else ("unaugmented", "transit")
    return min(
        names,
        key=lambda n: (
            -len(group_scores[n].get("meal_only", {}).get("complete_with_peaks", [])),
            group_scores[n]["all"]["nmse"],
            FAMILIES.index(n),
        ),
    )


def endpoints(source: Path, panel: str, split: dict, plan: dict, lock: dict) -> tuple:
    """Resolve original sealed endpoints and check their training membership."""
    dec = sealed_read(source / "decisions" / f"{panel}.json")
    parent = sealed_read(source / "parents" / f"{panel}.json")
    transit = sealed_read(source / "fits" / panel / "transit.json")
    if (
        dec["artifact_sha256"] != lock["decisions"][panel]
        or dec["plan"] != plan["artifact_sha256"]
        or any(dec[k] != v for k, v in split.items())
        or dec["endpoints"]["parent"] != parent["artifact_sha256"]
        or dec["endpoints"]["transit"] != transit["artifact_sha256"]
    ):
        raise ValueError(f"Original panel or endpoint identity differs: {panel}")
    p, t = parent["value"], transit["value"]
    if (
        sorted(p["parent"]["fit_ids"]) != split["fit_ids"]
        or sorted(t["fit_ids"]) != split["fit_ids"]
        or t["reference"] != p
        or t["budget"] != study.BUDGET
    ):
        raise ValueError(f"Unexpected fit inputs or transit reference: {panel}")
    return {
        "unaugmented": p | {"choice": None, "calibration": None},
        "parent": p,
        "transit": t,
    }, dec


def score(name: str, model: dict, ids: list, rows: dict, variances: dict) -> dict:
    """Simulate using public forcing and target initials only, then measure."""
    family = "transit" if name == "transit" else "parent"
    return {
        i: checklist.measure(rows[i], study.predict(family, model, rows[i]), variances)
        for i in ids
    }


def run(dest: Path, source: Path = study.DEFAULT) -> dict:
    """Freeze selection from four training events per fold, then assess omitted rows."""
    rows = study.base.load_rows()
    plan, lock = (sealed_read(source / f"{name}.json") for name in ("plan", "choices"))
    splits = study.panels(set(rows))
    if (
        plan["training_sha256"] != content_sha256(rows)
        or splits != plan["panels"]
        or lock["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError("Original training rows, split or choices changed")
    splits["full"] = {
        f"{r}_ids": sorted(rows) for r in ("fit", "selection", "assessment")
    }
    archive = {}
    decisions = {}
    for key, split in splits.items():
        models, dec = endpoints(source, key, split, plan, lock)
        archive[key] = models, dec
        p = models["parent"]
        scores = {
            n: aggregate_groups(
                rows, score(n, m, split["selection_ids"], rows, dec["variances"])
            )
            for n, m in models.items()
        }
        decisions[key] = {
            "original_decision": dec["artifact_sha256"],
            "selected": choose(scores, p["choice"] is not None),
            "inherited_pulse": p["choice"],
            "selection_scores": scores,
        }
    choices = sealed_write(
        dest / "choices.json",
        {
            "protocol": "t2-saved-interpretable-meal-audit-v1",
            "original_choices": lock["artifact_sha256"],
            "selection": (
                "Pulse-free candidates only. Maximize strict meal passes "
                "on selection, "
                "then minimize all-event NMSE, then prefer fewer states."
            ),
            "decisions": decisions,
        },
    )
    result = {}
    for role, panels in (
        ("omitted", list(plan["panels"])),
        ("full_descriptive", ["full"]),
    ):
        combined = {n: {} for n in (*FAMILIES, "pulse_free_selected")}
        for key in panels:
            models, dec = archive[key]
            for n, m in models.items():
                metrics = score(n, m, dec["assessment_ids"], rows, dec["variances"])
                combined[n].update(metrics)
                if n == choices["decisions"][key]["selected"]:
                    combined["pulse_free_selected"].update(metrics)
        result[role] = {n: aggregate_groups(rows, ev) for n, ev in combined.items()}
    return sealed_write(
        dest / "summary.json",
        {
            "choices": choices["artifact_sha256"],
            "panels": splits,
            "test_accessed": False,
            "official_validation_accessed": False,
            **result,
        },
    )


def write_report(dest: Path, source: Path, result: dict) -> None:
    """Render both kinds of NMSE, the strict checklist, and the actual equations."""
    choices = sealed_read(dest / "choices.json")
    if choices["artifact_sha256"] != result["choices"]:
        raise ValueError("Summary and choices differ")
    parts = [
        "# Small T2 meal models",
        "",
        "Each of 16 public training events was omitted once. Eight other events "
        "determined the coefficients and four determined the optional family choice. "
        "The table covers the ten omitted meals without insulin infusion. NMSE "
        "averages equal-weight events. Each target uses its fold's fitting variance.",
        "",
        "| Model | Three-target NMSE | Insulin NMSE | Dominant peak timing MAE (min) | "
        "All prominent peaks matched | All checks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, groups in result["omitted"].items():
        meal = groups["meal_only"]
        parts.append(
            f"| {LABELS[name]} | {meal['nmse']:.5f} | {meal['target_nmse']['I']:.5f} | "
            f"{meal['peak_time_mae_min']:.1f} | "
            f"{len(meal['all_prominent_peaks'])}/{meal['event_count']} | "
            f"{len(meal['complete_with_peaks'])}/{meal['event_count']} |"
        )
    lines = parts
    lines += [
        "",
        "All checks cover meal-related rise, timing, final insulin, final-hour "
        "change and all prominent postmeal peaks. Matching all peaks requires equal "
        "numbers of prominent peaks and each timing error within 10 minutes. "
        "The pulse-free policy maximized "
        "selection meal passes, then minimized all-event three-target NMSE, then "
        "preferred fewer states. In folds where the transit fit inherited a pulse, "
        "the only eligible fitted endpoint was the unaugmented parent. This "
        "retrospective comparison reuses historical fits and optimizer budgets.",
        "",
        "## Equations and counts",
        "",
        "The operator Lτ(x; x₀) denotes a differential state y with "
        "τ dy/dt = x - y and y(0) = x₀. Brackets [x]₊ denote max(x, 0). "
        "G and I are measured glucose and insulin. M is filtered meal input "
        "and X is insulin action. G̃, Ĩ, T̃ and Ẽ denote centered/scaled "
        "plasma glucose, insulin, tissue glucose and endogenous glucose production. "
        "r and v are the scaled meal and infused-insulin inputs. B is fasting "
        "insulin, F is fasting glucose, δ = (G-F)/s_G and s denotes fit-event scale.",
        "",
        "The four-state parent uses the following equations.",
        "",
        "```text",
        "M = Lτm(r; 0)",
        "G = Lτg([μG + sG(g0 + gt T̃ + ge Ẽ + gm M)]₊; observed G(0))",
        "S = μI + sI(i0 + ie Ẽ + ir r + iv v + ig G̃)",
        "I = Lτi(max(S, B exp(-[-δ]₊)); observed I(0))",
        "X = Lτx(Ĩ; Ĩ(0))",
        "U = Uii + [μU - μUii + sU(d0 + dg G̃ + dt T̃ + dx X)]₊",
        "```",
        "",
        "G, I, M and X are the four differential states of the entire model. "
        "U is algebraic. There are 13 fitted weights and four fitted time constants. "
        "The fasting suppression gain is fixed at one. The fitted endpoint also "
        "stores training-derived centers, scales and fasting levels. The archived "
        "parent optionally adds q(t) to a target drive after taking its maximum. "
        "For selected source y, direction d, gain k and decay time τ, the pulse is "
        "q(t) = k s_target [d (y(0)-y_ref)/s_source]₊ exp(-t/τ). The scales and "
        "reference are calibrated on the fit events. See each fold below. "
        "This empirical initial transient is a prescribed "
        "time function, equivalent to one extra decay state in an autonomous "
        "implementation. The unaugmented model uses q=0 everywhere.",
        "",
        "The two-route family replaces M with the following four differential "
        "states. Each new lag starts at zero.",
        "",
        "```text",
        "H = L60(r; 0),  f = H/(K + H)",
        "M1 = Lτ1((1-f)r; 0),  M2 = Lτ2(f r; 0),  A = M1 + M2",
        "Z = Lτs(A; 0)",
        "Replace gm M by gm b A in the glucose drive.",
        "Add sI (c1 A + c2 Z + c3 Z tanh(δ)) to S.",
        "Replace dx X by dx X exp(c4 Z/(1+Z)) in U.",
        "```",
        "",
        "H measures recent meal input, M1 and M2 are putative transit routes, and "
        "Z represents delayed secretion. These are hypotheses. Together with G, I "
        "and X this gives seven differential states. The family uses 16 inherited "
        "active fitted scalars and nine additional ones (two transit times, one "
        "secretion time, K, b and four weights). It inherits the same optional pulse "
        "and training calibration. The allocation of meal input between parallel "
        "routes is a modeling hypothesis. The old meal weight and the extra "
        "glucose gain enter as a product, so 25 stored active fitted scalars need "
        "not give 25 independently identifiable parameters.",
        "",
        "## Saved coefficients and selections",
        "",
    ]
    for panel, decision in choices["decisions"].items():
        parent = os.path.relpath(source / "parents" / f"{panel}.json", dest)
        transit = os.path.relpath(source / "fits" / panel / "transit.json", dest)
        pulse = decision["inherited_pulse"]
        note = "The archived parent had no pulse."
        if pulse is not None:
            rev = pulse["revision"]
            note = (
                f"The archived pulse used {rev['source']}(0) in {pulse['target']}, "
                f"direction {rev['direction']}, gain {pulse['gain']:g}, "
                f"decay time {pulse['tau']:g} min."
            )
        lines.append(
            f"- {panel} selected {LABELS[decision['selected']].lower()}. "
            f"{note} [Parent coefficients]({parent}) · "
            f"[Transit coefficients]({transit})"
        )
    lines.extend(
        [
            "",
            "[Event and target scores](summary.json) · "
            "[Selection scores](choices.json)",
        ]
    )
    (dest / "REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=study.DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with _lock(args.output / "audit.lock"):
        summary = run(args.output, args.source)
        write_report(args.output, args.source, summary)
    for name, groups in summary["omitted"].items():
        meal = groups["meal_only"]
        print(name, meal["nmse"], len(meal["complete_with_peaks"]), meal["event_count"])


if __name__ == "__main__":
    main()
