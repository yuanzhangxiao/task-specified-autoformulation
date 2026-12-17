"""Audit generated input clauses against a sealed training-only diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import specification_revision as rev

SOURCE = Path("output/specification-revision-20261216")
OUTPUT = Path("output/specification-decisions-20261217")

# The reference requires some response. It cannot adjudicate whether a
# current-only response suffices. Score only the implication named here.
REFERENCE = {
    "reference": ("Support a response", "required_effect_supported"),
    "incomplete": ("Require a response", "omission_identified"),
    "incorrect": ("Reject the prohibition", "contradicted"),
    "over_restrictive": ("Reject current-only", None),
    "ambiguous": ("Choose one reading", None),
}


def _check_evidence(ev: dict) -> None:
    """Check recorded witness fields and bounds independently of the decision."""
    for hypothesis, targets in ev["excluded"].items():
        if not targets or ev["initialization"] not in rev.SHARED or ev["conflict"]:
            raise ValueError("Missing witness or shared preparation")
        for target, w in targets.items():
            a, b = map(Fraction, w["observations"])
            delta = b - a
            x, y = w["driver_values"]
            if (
                target != w["target"]
                or len(set(w["events"])) != 2
                or not all(k.startswith("train_") for k in w["events"])
                or w["other_changes"]
                or w["time"] < w["first_changed_knot"]
                or (hypothesis == rev.NOW and x != y)
                or (x == y and w["time"] == w["first_changed_knot"])
                or w["difference"] != float(delta)
                or w["error_bound"] != abs(float(delta)) / 2
                or not 0 <= Fraction(w["tolerance"]) < abs(delta) / 2
            ):
                raise ValueError("Invalid or insufficient training witness")


def _abstention_reason(ev: dict) -> str:
    """Explain why the recorded contrasts do not establish a response."""
    if ev["initialization"] not in rev.SHARED or ev["conflict"]:
        return "Review preparation or data"
    if not ev["pairs"]:
        return "No matched schedules"
    if rev.NONE in ev["excluded"]:
        return "Response identified, history unresolved"
    if ev["contrasts"] and not ev["isolated_pairs"]:
        return "Other supplied signals changed"
    return "No isolated contrast above tolerance"


def assess(kind: str, decision: dict) -> str:
    """Score the response question only. Unresolved preserves no credit."""
    if decision["confidence"] == "unresolved":
        return "abstention"
    expected = REFERENCE[kind][1]
    if expected is None:
        return "reference_silent"
    proposal = {h for reading in decision["proposal"] for h in reading}
    if decision["judgement"] == expected and proposal and rev.NONE not in proposal:
        return "agreement"
    return "disagreement"


def _summarize(rows: list[dict], kind: str) -> dict:
    """Separate the coverage denominator from the decidable reference subset."""
    decisions = [r["cases"][kind] for r in rows]
    count = Counter(x["score"] for x in decisions)
    graded = count["agreement"] + count["disagreement"]
    return {
        "cases": len(rows),
        "decided": len(rows) - count["abstention"],
        "abstentions": count["abstention"],
        "reference_silent": count["reference_silent"],
        "agreement": count["agreement"],
        "disagreement": count["disagreement"],
        "reference_accuracy_given_scored": count["agreement"] / graded
        if graded
        else None,
        "actions": dict(Counter(x["action"] for x in decisions)),
        "judgements": dict(Counter(x["judgement"] for x in decisions)),
        "numerical_hints_among_abstentions": sum(
            x["score"] == "abstention"
            and r["numerical"]["confidence"] == "numerical_support"
            for x, r in zip(decisions, rows, strict=True)
        ),
    }


def audit(source: Path) -> dict:
    """Verify the archive and replay the five decisions without new model fits."""
    report = sealed_read(source / "report.json")
    diagnosis = sealed_read(source / "diagnosis.json")
    if report["diagnosis"] != diagnosis["artifact_sha256"]:
        raise ValueError("Mismatched diagnosis")
    settings = diagnosis["settings"]
    tasks = diagnosis["tasks"]
    if (
        not tasks
        or tasks.keys() != settings["inputs"].keys()
        or tasks.keys() != report["numerical"].keys()
    ):
        raise ValueError("Incomplete training archive")
    rows = []
    for task, drivers in sorted(tasks.items()):
        contract = settings["inputs"][task]["contract"]
        advice = report["numerical"][task]
        if (
            drivers.keys() != set(contract["required_inputs"])
            or drivers.keys() != advice.keys()
        ):
            raise ValueError("Missing or unexpected driver")
        for driver, saved in sorted(drivers.items()):
            ev = saved["evidence"]
            if ev["initialization"] != contract["initialization_mode"]:
                raise ValueError("Preparation differs from contract")
            _check_evidence(ev)
            replay = {k: rev.decide(c, ev) for k, c in rev.variants(driver).items()}
            if replay != saved["cases"] or replay.keys() != REFERENCE.keys():
                raise ValueError("Archived decisions do not match replay")
            cases = {}
            for kind, decision in replay.items():
                score = assess(kind, decision)
                cases[kind] = decision | {
                    "score": score,
                    "reason_if_unresolved": _abstention_reason(ev)
                    if score == "abstention"
                    else None,
                }
            rows.append(
                {
                    "task": task,
                    "driver": driver,
                    "cases": cases,
                    "evidence": ev,
                    "units": contract.get("units", {}),
                    "numerical": advice[driver],
                }
            )
    return {
        "protocol": "specification-decision-audit-1",
        "source_report": report["artifact_sha256"],
        "source_diagnosis": report["diagnosis"],
        "error_sd": settings["error_sd"][0],
        "tasks": len(tasks),
        "by_type": {k: _summarize(rows, k) for k in REFERENCE},
        "rows": rows,
    }


def render(result: dict) -> str:
    """Explain the conditional conclusions and show the underlying measurements."""
    rows = result["rows"]
    hints = sum(r["numerical"]["confidence"] == "numerical_support" for r in rows)
    confirmed = [
        r for r in rows if set(r["evidence"]["excluded"]) == {rev.NONE, rev.NOW}
    ]
    lines = [
        "# What the specification check decided",
        "",
        f"Each row uses the same {len(rows)} input obligations across "
        f"{result['tasks']} tasks. The five variants reuse observations. "
        "Each decision concerns one input's effect on the outputs.",
        "",
        "| Variant | Question | Deductions | Abstentions | "
        "Reference agreement among scored decisions |",
        "|---|---|---:|---:|---:|",
    ]
    for kind, (question, _) in REFERENCE.items():
        s = result["by_type"][kind]
        n = s["agreement"] + s["disagreement"]
        score = f"{s['agreement']}/{n}" if n else "Unscored"
        lines.append(
            f"| {kind.replace('_', ' ').capitalize()} | {question} | "
            f"{s['decided']}/{s['cases']} | {s['abstentions']} | {score} |"
        )
    lines += [
        "",
        "The reference requires some response. It leaves the choice between "
        "present and past input values open. Agreement measures the broad "
        "response decision only. There is no independent label for the full "
        "revision. Preserving an unresolved clause earns no credit. Confidence "
        "categories describe evidence strength without assigning probabilities.",
        "",
        "## What the pipeline returned",
        "",
        "| Variant | Conditional conclusion and action | When unresolved |",
        "|---|---|---|",
    ]
    for kind in REFERENCE:
        outputs = [set(), set()]
        for r in rows:
            d = r["cases"][kind]
            label = (
                d["action"]
                if d["score"] == "abstention"
                else f"{d['judgement']} → {d['action']}"
            )
            outputs[int(d["score"] == "abstention")].add(label.replace("_", " "))
        lines.append(
            f"| {kind.replace('_', ' ').capitalize()} | "
            + " | ".join(", ".join(sorted(x)) or "—" for x in outputs)
            + " |"
        )
    lines += [
        "",
        "Each record in [audit.json](audit.json) includes the original readings, "
        "surviving readings, proposed replacement, affected targets and evidence. "
        "A proposal is for review. Preserving an unresolved restriction leaves "
        "it open for investigation.",
        "",
        f"For {len(confirmed)} inputs, both independence and current-only "
        "response failed. All five variants therefore lead to the same proposal "
        "for those inputs. Allow earlier input values to affect predictions. "
        "An observed state can carry that history.",
        "",
        "## Why a restriction failed",
        "",
        "With deterministic predictions, shared preparation, matching initial "
        "observations and other supplied histories, independence forces equal "
        "predictions. Current-only response also forces equality when the input "
        "values coincide again. At least one error must reach half the observed "
        f"gap. The tolerance per observation is {result['error_sd']} times its "
        "target's pooled training standard deviation. The audit rechecks the "
        "archived witness arithmetic and decision replay, relying on the archive "
        "for matching.",
        "",
        "| Task / input | Restriction excluded | Events | Time | Inputs | "
        "Target observations | Error bound | Tolerance |",
        "|---|---|---|---:|---|---|---:|---:|",
    ]
    for r in rows:
        for restriction, targets in r["evidence"]["excluded"].items():
            for t, w in targets.items():
                a, b = w["observations"]
                x, y = w["driver_values"]
                lines.append(
                    f"| {r['task']} / {r['driver']} | "
                    f"{restriction.replace('_', ' ')} | "
                    f"{' / '.join(w['events'])} | {w['time']:g} | {x:g} / {y:g} | "
                    f"{t} {a:.3f} / {b:.3f} {r['units'].get(t, '')} | "
                    f"{w['error_bound']:.3f} | {w['tolerance']:.4g} |"
                )
    lines += [
        "",
        "## What remained open",
        "",
        f"Numerical edits passed for {hints} inputs. A passing edit motivates "
        "investigation. It cannot establish "
        "necessity or resolve a reading. The same fit evidence is shared across "
        "variants.",
        "",
        "| Task / input | Reason for abstention | Separate numerical evidence |",
        "|---|---|---|",
    ]
    for r in rows:
        reasons = {x["reason_if_unresolved"] for x in r["cases"].values()} - {None}
        if not reasons:
            continue
        n = r["numerical"]
        note = "No numerical recommendation"
        if n["already_explained"]:
            note = "Existing fit already explains the contrast"
        if n["confidence"] == "numerical_support":
            note = (
                f"{len(n['passing_edits'])} edits passed across "
                f"{n['parents_screened']} screened parents"
            )
        lines.append(
            f"| {r['task']} / {r['driver']} | {', '.join(sorted(reasons))} | {note} |"
        )
    return "\n".join(lines) + "\n"


def run(source: Path, output: Path) -> dict:
    """Resume only with the same sealed input and decisions."""
    result = sealed_write(output / "audit.json", audit(source))
    (output / "REPORT.md").write_text(render(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(run(args.source, args.output)["artifact_sha256"])
