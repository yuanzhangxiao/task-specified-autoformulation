"""Summarize all training decisions without conditioning counts on successful fits."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import assess_breadth_panel as panel
from scripts import forecast_acceptance as original
from scripts import report_revision_comparison as comparison


def _seconds(snapshot: dict) -> float | None:
    """Do not silently turn an interrupted, missing timing into a zero."""
    values = [v for step in snapshot.values() for v in step.values()]
    return sum(values) if None not in values else None


def retention(group: list[tuple[dict, dict]], width: str) -> dict:
    """Separate displacement in screening from agreement changes on shared parents."""
    counts = Counter()
    for record, _ in group:
        base, candidate = (record["arms"][k] for k in ("2", width))
        later = candidate["stages"][-1]["records"]
        for key, before in base["stages"][-1]["records"].items():
            if base["evaluated"][key] != candidate["evaluated"][key]:
                raise ValueError("A common parent changed its repair or identity")
            counts["original_finalists"] += 1
            if key not in later:
                counts["screened_out"] += 1
                if key == base["winner"]:
                    counts["winner_screened_out"] += 1
                continue
            after = later[key]
            state = tuple(
                "agreed" if r["routing"]["numerical_agreement"] else "unconfirmed"
                for r in (before, after)
            )
            counts["_to_".join(state)] += 1
            if key == base["winner"]:
                counts[
                    "winner_eligible" if after["eligible"] else "winner_ineligible"
                ] += 1
    return dict(counts)


def summarize(group: list[tuple[dict, dict]], width: str) -> dict:
    """Charge shared receipts once per arm. Extra controls are diagnostic only."""
    costs = Counter()
    routes = Counter()
    checks = Counter()
    outcomes = Counter()
    stages = {name: Counter() for name in ("first", "second", "deep")}
    for rec, wall in group:
        arm = rec["arms"][width]
        costs.update(
            {
                k: arm[k]
                for k in (
                    "calls",
                    "reserved",
                    "sensitivity_calls_separate",
                    "retry_calls_included",
                    "repair_calls_included",
                    "shortfall",
                )
            }
        )
        costs["scheduled"] += arm["ceiling"]
        costs["structures"] += arm["unique"]["structure"]
        costs["graphs"] += arm["unique"]["graph"]
        costs["scheduled_with_evidence"] += 0 if rec["blockers"] else arm["ceiling"]
        outcomes["unavailable_schedule"] += int(bool(rec["blockers"]))
        outcomes["supported"] += int(bool(arm["winner"]))
        outcomes["failed_admission"] += int(not arm["winner"] and not rec["blockers"])
        outcomes["wide_winner"] += int(
            bool(arm["winner"]) and not arm["evaluated"][arm["winner"]]["previous"]
        )
        outcomes["repaired_winner"] += int(
            bool(arm["winner"]) and arm["evaluated"][arm["winner"]]["repair"]
        )
        for stage in arm["stages"]:
            record = stages[stage["stage"]]
            record["attempted"] += len(stage["records"])
            record["advanced"] += len(stage["survivors"])
            record["graphs_advanced"] += stage["unique"]["graph"]
            record["calls"] += sum(r["calls"] for r in stage["records"].values())
            record["repairs_advanced"] += sum(
                arm["evaluated"][k]["repair"] for k in stage["survivors"]
            )
        outcomes["repairs_screened"] += arm["repairs"]["screened"]
        for model in arm["stages"][-1]["records"].values():
            routes[model["routing"]["action"]] += 1
            checks["agreement_unconfirmed"] += int(
                not model["routing"]["numerical_agreement"]
            )
            checks["blocked_by_final_guard"] += int(
                not model["admission"] and not model["eligible"]
            )
        duration = _seconds({k: v for k, v in wall[width].items() if k != "control"})
        if duration is None:
            costs["missing_timing"] += 1
        else:
            costs["search_seconds"] += duration
    if costs["missing_timing"]:
        del costs["search_seconds"]
    if costs["calls"] != sum(s["calls"] for s in stages.values()):
        raise ValueError("Mismatched cost")
    return {
        "labels": len(group),
        "cost": dict(costs),
        "decisions": dict(outcomes),
        "stages": {k: dict(v) for k, v in stages.items()},
        "actions": dict(routes),
        "checks": dict(checks),
    }


def control(record: dict, wall: dict) -> dict:
    """Measure losses from screening without adding the discarded fits to selection."""
    arm = record["arms"][str(panel.search.CONTROL)]
    test = arm["exhaustive"]
    retained = arm["stages"][-1]["records"]
    return {
        "winner": test["winner"],
        "retained": test["winner_retained"],
        "eligible": test["eligible"],
        "deep": list(retained),
        "extra_search_calls": test["extra_calls"],
        "extra_sensitivity_calls": sum(
            s["sensitivity_calls"] for s in test["extra"].values()
        ),
        "extra_seconds": _seconds(
            {"extra": wall[str(panel.search.CONTROL)]["control"]}
        ),
        "missed_eligible": sorted(set(test["eligible"]) - retained.keys()),
    }


def symptoms(fit: dict) -> dict:
    """Describe overlapping symptoms in a retained fit across resolution levels."""
    trials = fit["attempts"]
    pooled = [t for t in trials if t["stage"] == "pooled"]
    starts = set(range(len(fit["starts"])))
    missing = starts - {t["start"] for t in pooled if "report" in t}
    return {
        "budget_stages": sorted({t["stage"] for t in trials if t["stop"] == "budget"}),
        "protected_violations": {
            str(t["start"]): t["violations"]
            for t in trials
            if t["stage"] == "protected" and t.get("violations")
        },
        "missing_pooled_replay": sorted(missing),
        "all_pooled_calls_failed": sorted(
            i
            for i in missing
            if any(t["start"] == i and t["calls"] for t in pooled)
            and all(t["calls"] == t["failures"] for t in pooled if t["start"] == i)
        ),
    }


def unresolved(here: Path, record: dict) -> dict:
    """Count a finalist once within each width, excluding the exhaustive controls."""
    out = {}
    for width, arm in record["arms"].items():
        failures = {}
        for key, row in arm["stages"][-1]["records"].items():
            if row["routing"]["numerical_agreement"]:
                continue
            _, fit = panel.terminal(here, arm, key)
            if fit["numerical_agreement"]:
                raise ValueError("Inconsistent numerical route")
            failures[key] = symptoms(fit)
        out[width] = failures
    return out


def warning_audit(here: Path, record: dict) -> dict:
    """Describe possible warning routes only. No edit, forecast or rank is allowed.

    The existing procedure requires a failed revision round before using these
    checks. The breadth pilot has no such round, so this is only a diagnostic.
    """
    pool = sealed_read(here / "pool.json")["result"]
    entries = panel.search._entries(pool)
    out = {}
    for width, arm in record["arms"].items():
        if arm["winner"]:
            continue
        checks = {}
        for key, row in arm["stages"][-1]["records"].items():
            entry = entries[key]
            if entry["repair"] or row["admission"] != ["review_equations"]:
                continue
            first, fit = panel.terminal(here, arm, key)
            decision = fit["decision"]
            if not original._eligible(
                decision
                | {
                    "numerical_agreement": fit["numerical_agreement"],
                    "admission": row["admission"],
                }
            ):
                continue
            reasons = original.check(
                pool["responses"], entry["spec"], pool["train"], fit
            )
            if not reasons:
                reasons = panel.search.gates._checks(pool, entry["spec"], fit, first)[
                    "violations"
                ]
            checks[key] = {"violations": reasons, "training_nmse": fit["nmse"]}
        if checks:
            out[width] = checks
    return out


def guard(case: dict, key: str) -> dict:
    """Reuse the incumbent criteria only where the two event sets coincide."""
    width, reference = key.split("_minus_")
    pair = case["paired"][key]
    if pair["lost"] or pair["gained"] or case["arms"][width]["failed"]:
        return {"status": "different_coverage_or_failure"}
    if not pair["paired"]:
        return {"status": "no_forecasts"}
    restricted = {
        "arms": {
            reference: case["arms"][reference],
            "revision": case["arms"][width],
        },
        "paired": {"revision_minus_" + reference: pair},
    }
    reasons = comparison.reasons(restricted, reference)
    return {"status": "regression" if reasons else "preserved", "reasons": reasons}


def report(root: Path, scores: Path) -> dict:
    """Verify the common plan and exact comparison before summarizing totals."""
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "locked.json")
    evaluation = sealed_read(scores / "plan.json")
    result = sealed_read(scores / "summary.json")
    if (
        lock["plan"] != plan["artifact_sha256"]
        or plan["policy"] != panel.experiment.POLICY
        or lock["choices"].keys() != plan["source"]["choices"].keys()
        or evaluation["lock"] != lock["artifact_sha256"]
        or result["evaluation"] != evaluation["artifact_sha256"]
        or set(result["cases"]) != set(panel.search.study.TASKS)
    ):
        raise ValueError("Unverified assessment")
    implementation = content_hash(
        [
            Path(__file__).read_text(),
            Path(original.__file__).read_text(),
            Path(panel.__file__).read_text(),
            Path(comparison.__file__).read_text(),
        ]
    )
    labels = {}
    exhaustive = {}
    timing = {}
    warnings = {}
    numerical = {}
    for label, digest in lock["choices"].items():
        record = sealed_read(root / label / "summary.json")
        wall = sealed_read(root / label / "elapsed.json")
        if record["label"] != label or record["artifact_sha256"] != digest:
            raise ValueError("Mismatched label")
        labels[label] = (record, wall)
        numerical[label] = panel.search.storage.checkpoint(
            scores / label,
            "unresolved",
            content_hash([implementation, digest, result["artifact_sha256"]]),
            partial(unresolved, root / label, record),
        )
        warnings[label] = panel.search.storage.checkpoint(
            scores / label,
            "diagnostic_warnings",
            content_hash([implementation, digest, result["artifact_sha256"]]),
            partial(warning_audit, root / label, record),
        )
        timing[label] = wall["artifact_sha256"]
        if label.endswith("/full"):
            exhaustive[label] = control(record, wall)
    by_group = {}
    for task in ("all", *panel.search.study.TASKS):
        group = [
            v for k, v in labels.items() if task == "all" or k.startswith(task + "/")
        ]
        by_group[task] = {
            w: summarize(group, w) | {"compared_to_two": retention(group, w)}
            for w in panel.WIDTHS
        }
    return sealed_write(
        scores / "costs.json",
        {
            "implementation": implementation,
            "diagnostic_warnings": warnings,
            "unconfirmed_terminals": numerical,
            "assessment": result["artifact_sha256"],
            "timing": timing,
            "work": by_group,
            "no_regression": {
                task: {k: guard(c, k) for k in c["paired"]}
                for task, c in result["cases"].items()
            },
            "exhaustive": exhaustive,
            "pool_seconds": _seconds(
                {"generation": {k: w["generation"] for k, (_, w) in labels.items()}}
            ),
            "promote": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "scores"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    print(report(args.root, args.scores)["artifact_sha256"])
