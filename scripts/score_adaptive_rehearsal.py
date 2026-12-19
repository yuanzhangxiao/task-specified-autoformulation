"""Compare two complete protected searches after both training choices are locked.

The scorer never fits, changes a route or substitutes an earlier forecast. All
errors use training scales and public initial information on omitted train events.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import adaptive_fitting
from autoformalism.staged_topology import content_hash
from scripts import load_feedback_fit as receipts
from scripts import matched_locks as ledgers
from scripts import report_revision_comparison as gates
from scripts import run_adaptive_rehearsal as runner
from scripts import score_matched_revisions as replay

study = receipts.study
ARMS = ("control", "adaptive")
PAIR = "adaptive_minus_control"
_COUNTERS = (
    "start_rescues",
    "restored",
    "probe_calls",
    "pooled_extra_calls",
    "protected_extra_calls",
)


def _charges(fit: dict, limit: int) -> Counter:
    """One allowance per independent start, including all attempts and grids."""
    used = Counter()
    for shot in fit["attempts"]:
        if shot["start"] not in (0, 1) or not 0 <= shot["calls"] <= limit:
            raise ValueError("Invalid start or attempt cost")
        used[shot["start"]] += shot["calls"]
    if (
        fit["calls_per_start"] != limit
        or used.total() != fit["search_calls"]
        or any(n > limit for n in used.values())
    ):
        raise ValueError("Search exceeded a start allowance or changed cost")
    extra = fit.get("adaptive") or {}
    counts = Counter({k: extra.get(k, 0) for k in _COUNTERS})
    if (
        any(type(n) is not int or n < 0 for n in counts.values())
        or counts["restored"] > counts["start_rescues"]
        or any(n > used.total() for n in counts.values())
    ):
        raise ValueError("Invalid adaptive counters")
    return counts


def _symptoms(fit: dict) -> Counter:
    """Count unresolved starts once, keeping only the last accepted resolution."""
    pooled = [a for a in fit["attempts"] if a["stage"] == "pooled"]
    missing = set(range(len(fit.get("starts", ())))) - {
        a["start"] for a in pooled if "report" in a
    }
    failures = {
        a["start"] for a in pooled if a["calls"] and a["calls"] == a["failures"]
    } - {a["start"] for a in pooled if a["calls"] > a["failures"]}
    stops = {(a["stage"], a["start"]) for a in fit["attempts"] if a["stop"] == "budget"}
    return Counter(
        missing_pooled_replay=len(missing),
        all_evaluations_failed=len(missing & failures),
        pooled_budget_stops=sum(stage == "pooled" for stage, _ in stops),
        protected_budget_stops=sum(stage == "protected" for stage, _ in stops),
        continuations=sum("continuation" in a for a in pooled),
        accepted_continuations=sum(
            a.get("continuation", {}).get("accepted", False) for a in pooled
        ),
    )


def _candidate(folder: Path, row: dict, policy: dict) -> tuple[Counter, Counter]:
    """Charge either retry outcome, including declined warm starts."""
    name = row["id"] + ".json"
    first = sealed_read(folder / "fits" / name)["result"]
    retry = sealed_read(folder / "recovery" / name)["result"]
    counts = _charges(first, policy["calls_per_start"])
    second = (
        retry["result"]
        if retry["status"] == "recovered"
        else retry.get("declined_result")
    )
    if (
        content_hash(first) != row["original_sha256"]
        or content_hash(retry) != row["recovery_sha256"]
        or retry["parent_sha256"] != row["original_sha256"]
        or retry["search_calls"] != (second or {}).get("search_calls", 0)
        or retry["search_calls"] != row["retry_calls"]
        or row["search_calls"] != first["search_calls"] + retry["search_calls"]
        or row["sensitivity_calls"]
        != (first["information"] or {}).get("calls", 0) + retry["information_calls"]
    ):
        raise ValueError("Candidate work differs from fit receipts")
    if second:
        counts.update(_charges(second, policy["retry_calls_per_start"]))
    for fit in (first, second):
        if fit is not None and (
            ("adaptive" in fit) != adaptive_fitting.enabled()
            or ("adaptive" in fit and fit["adaptive"] != adaptive_fitting.ledger(fit))
        ):
            raise ValueError("Fitting policy or transfer ledger changed")
    return counts, _symptoms(second if retry["status"] == "recovered" else first)


def _work(folder: Path, joint: dict, choice: dict) -> dict:
    """Reconcile the full ledger, with nested charges reported separately."""
    work = ledgers._work(joint, choice)
    base = study.base.POLICY
    policy = study.engine._policy(
        base["parents"], base["calls"], joint=True, guarded=True
    )
    stats = Counter(dict.fromkeys(_COUNTERS, 0))
    retained = Counter()
    branches = joint.get("branches", [])
    cap = 2 * policy["max_probe_arms"] * policy["probe_calls_per_start"]
    if len(branches) > policy["max_parents"]:
        raise ValueError("Unexpected parent count")
    for b in branches:
        if (
            len(b["trials"]) > policy["max_trials_per_parent"]
            or not 0 <= b["probe_calls"] <= cap
        ):
            raise ValueError("Too many revisions or probe calls")
        for row in (b["parent"], *b["trials"]):
            charges, symptoms = _candidate(folder, row, policy)
            stats.update(charges)
            retained.update(symptoms)
    probe = study.response_trials.POLICY
    for trial in choice.get("trials", {}).values():
        arms = trial.get("arms", [])
        if len(arms) > len(probe["order"]):
            raise ValueError("Too many restricted response trials")
        for arm in arms:
            starts = arm.get("starts", [])
            if len(starts) > probe["starts"] or any(
                not 0 <= s["shot"]["calls"] <= probe["calls"] for s in starts
            ):
                raise ValueError("Restricted search exceeded its allowance")
    protected = study.protected_response.POLICY
    limits = (protected["calls_per_start"], protected["retry_calls_per_start"])
    stages = choice.get("confirmation", {}).get("stages", [])
    if len(stages) > len(limits):
        raise ValueError("Unregistered final retry")
    for stage, limit in zip(stages, limits[: len(stages)], strict=True):
        if len(stage["attempts"]) != protected["starts"] or any(
            not 0 <= s["calls"] <= limit for s in stage["attempts"]
        ):
            raise ValueError("Final confirmation exceeded its allowance")
    work.update(
        parent_calls=sum(b["parent"]["search_calls"] for b in branches),
        revision_calls=sum(r["search_calls"] for b in branches for r in b["trials"]),
        parents=len(branches),
        revisions=sum(len(b["trials"]) for b in branches),
        confirmed=sum(
            r["numerical_agreement"]
            for b in branches
            for r in (b["parent"], *b["trials"])
        ),
    )
    return {
        "calls": work,
        "included_adaptive": dict(stats),
        "retained_diagnostics": dict(retained),
    }


def _verify_arm(
    directory: Path, expected: str, tasks: tuple
) -> tuple[dict, dict, dict]:
    """Bind the model, omission list, cost and schedule evidence for every decision."""
    plan, lock = receipts._index(directory)
    cases = plan["construction"]["cases"]
    if lock["artifact_sha256"] != expected or cases.keys() != set(tasks):
        raise ValueError("Wrong arm or missing benchmark")
    records, work = {}, {}
    for label, pin in lock["choices"].items():
        name, fold = label.split("/")
        case = cases[name]
        src = directory / label
        choice = sealed_read(src / "choice.json")
        cover = sealed_read(src / "coverage.json")
        data, model = cover["input"], choice["model"]
        timing = sealed_read(src / "timing.json")
        if (
            timing["choice"] != pin
            or choice["artifact_sha256"] != pin
            or choice["plan"] != lock["plan"]
            or cover["plan"] != lock["plan"]
            or choice["coverage"] != cover["artifact_sha256"]
            or choice["omitted"] != case["splits"][fold]
            or choice["omitted"] != data["omitted"]
            or choice["route"] not in {"abstain", "warning", "original"}
            or (choice["route"] == "abstain") != (model is None)
        ):
            raise ValueError("Mismatched choice, schedule or timing")
        joint, folder = {}, src / "joint"
        if choice["joint"] is not None:
            folder, joint, _ = receipts._source(
                directory, None, label, plan, choice, cover
            )
        elif (
            model
            or choice.get("reason") != "missing schedule evidence"
            or not cover["screen"]["blockers"]
        ):
            raise ValueError("Unverified abstention")
        if model is not None:
            if (
                model["status"] != "selected"
                or model.get("guarded") is not True
                or model["artifact_sha256"]
                != content_hash(
                    {k: v for k, v in model.items() if k != "artifact_sha256"}
                )
            ):
                raise ValueError("Invalid selected model")
            replay.integrated_forecast._verify(
                model["contract"], model["spec"], model["fit"]
            )
        records[label] = (choice, data)
        work[label] = _work(folder, joint, choice) | {
            "timing": {k: timing[k] for k in ("cpu_seconds", "elapsed_seconds")}
        }
    return plan, records, work


def _verified(root: Path, tasks: tuple) -> tuple:
    """Verify the entire pair before opening omitted outcomes for scoring."""
    lock = runner.verify(root, tasks)
    if lock["arms"].keys() != set(ARMS):
        raise ValueError("Require both policies")
    plans, records, costs = {}, {}, {}
    for arm in ARMS:
        with runner.mode(arm):
            plans[arm], records[arm], costs[arm] = _verify_arm(
                root / arm, lock["arms"][arm], tasks
            )
    a, b = ARMS
    if plans[a]["construction"]["cases"] != plans[b]["construction"]["cases"]:
        raise ValueError("Different training releases")
    for label, (control, data) in records[a].items():
        other, duplicate = records[b][label]
        ma, mb = control["model"], other["model"]
        if data != duplicate or (
            ma
            and mb
            and (
                ma["fit"]["scales"] != mb["fit"]["scales"]
                or ma["contract"] != mb["contract"]
                or ma["layout"] != mb["layout"]
            )
        ):
            raise ValueError("Mismatched comparison inputs")
    return lock, plans[a], records, costs


def _total(values: list[dict]) -> dict:
    """Never report partial or interrupted job timings as complete totals."""
    totals = {}
    for key in ("calls", "included_adaptive", "retained_diagnostics"):
        tally = Counter()
        for row in values:
            tally.update(row[key])
        totals[key] = dict(tally)
    timing = {}
    for key in ("cpu_seconds", "elapsed_seconds"):
        samples = [r["timing"][key] for r in values]
        if any(v is not None and (not isfinite(v) or v < 0) for v in samples):
            raise ValueError("Invalid worker duration")
        timing[key] = None if None in samples else sum(samples)
    return totals | {"timing": timing}


def _describe(choice: dict) -> dict:
    """Compare actual equations and parameters independently of the study key."""
    model = choice["model"]
    result = {
        "route": choice["route"],
        "reason": choice.get("reason"),
        "recovered": bool(choice.get("recovered")),
    }
    if model:
        formula = model["spec"]["formula"]
        result.update(
            id=model["id"],
            equations=content_hash([formula["equations"], formula["initializers"]]),
            parameters=content_hash(model["fit"]["parameters"]),
            resolution=model["fit"]["rk4_substeps"],
        )
    return result


def _pair(events: dict) -> dict:
    """Compare each output only across events served by both arms."""
    left, right = (events[arm] for arm in ARMS)
    result = replay._paired(left, right)
    common = result["by_event"]
    if common:
        result["per_target_delta_nmse"] = {
            k: fmean(
                right[e]["per_target"][k] - left[e]["per_target"][k] for e in common
            )
            for k in left[next(iter(common))]["per_target"]
        }
    return result


def _issues(arms: dict, pair: dict) -> list[str]:
    """Apply the earlier guard without comparing extrema across unequal panels."""
    a, b = (arms[k] for k in ARMS)
    issues = []
    if a["decision"]["full"] and not b["decision"]["full"]:
        issues.append("lost_full_fit")
    if pair["lost"] or pair["gained"]:
        issues.append("coverage_or_failure")
        if any(
            f["review"] != "verified"
            for f in b["folds"].values()
            if f["route"] != "abstain"
        ):
            issues.append("mechanism")
        return issues
    common = {
        "arms": {"control": a, "revision": b},
        "paired": {"revision_minus_control": pair},
    }
    return issues + gates.reasons(common, "control")


def _case(
    out: Path, pin: str, name: str, case: dict, records: dict, limit: float
) -> tuple[dict, dict]:
    """Review the fitted training complement, then replay the locked forecast."""
    _, rows, data = study.engine._input(name, [])
    if data != case["data"]:
        raise ValueError("Training release changed")
    public = study.engine.intake.public.PUBLIC / data["release"]
    events = {k: {} for k in ARMS}
    folds = {k: {} for k in ARMS}
    for fold, omit in case["splits"].items():
        label = f"{name}/{fold}"
        train = [e for e in rows if e["trajectory_id"] not in omit]
        hold = [e for e in rows if e["trajectory_id"] in omit]
        subset = data | {
            "events": [e["trajectory_id"] for e in train],
            "omitted": omit,
            "fold_sha256": content_hash(train),
        }
        for arm in ARMS:
            choice, expected = records[arm][label]
            if expected != subset:
                raise ValueError("Changed fitting data")
            d = {
                "route": choice["route"],
                "omitted": omit,
                "arms": {arm: {"model": choice["model"]}},
            }
            key = content_hash([pin, choice["artifact_sha256"], arm, label])
            with runner.mode(arm):
                result = replay.checkpoint(
                    out / label,
                    arm,
                    key,
                    partial(replay._evaluate, public, train, hold, d, arm),
                )
            if sorted(x["event"] for x in result["rows"]) != omit:
                raise ValueError("Expected one score per omitted event")
            events[arm].update({x["event"]: x for x in result["rows"]})
            folds[arm][fold] = _describe(choice) | {
                "evaluation": content_hash(result),
                "review": (result["review"] or {}).get("status"),
                "omitted": omit,
            }
    summaries = {}
    for arm, ledger in events.items():
        scores = list(ledger.values())
        decisions = folds[arm]
        d = replay.forecast_decision.summarize(
            scores, decisions["full"]["route"] != "abstain", limit=limit
        )
        summaries[arm] = {
            "decision": d,
            "folds": decisions,
            "passed_with_review": d["passed"]
            and all(x["review"] == "verified" for x in decisions.values()),
            "abstained": sum(x["status"] == "abstained" for x in scores),
            "failed": sum(x["status"] == "failed" for x in scores),
            "excursion_misses": sum(bool(x.get("misses")) for x in scores),
            "issued_landmarks": replay._landmarks(scores),
        }
    pair = _pair(events)
    return {
        "arms": summaries,
        "paired": {PAIR: pair},
        "issues": _issues(summaries, pair),
    }, events


def _aggregate(cases: dict, rows: dict) -> dict:
    """Report conditional means separately from losses on common events."""
    arms = {}
    for arm, events in rows.items():
        panels = [v["arms"][arm] for v in cases.values()]
        folds = [f for p in panels for f in p["folds"].values()]
        good = {e: x["nmse"] for e, x in events.items() if x["status"] == "forecast"}
        arms[arm] = {
            "expected": len(events),
            "forecasted": len(good),
            "issued_nmse": fmean(good.values()) if good else None,
            "worst_issued": max(good.values(), default=None),
            "worst_event": max(good, key=good.get, default=None),
            "routes": dict(Counter(f["route"] for f in folds)),
            "reviews": dict(Counter(f["review"] for f in folds if f["review"])),
            **{
                key: sum(p[key] for p in panels)
                for key in (
                    "passed_with_review",
                    "abstained",
                    "failed",
                    "excursion_misses",
                )
            },
        }
    return {"arms": arms, "paired": {PAIR: replay._paired(*(rows[a] for a in ARMS))}}


def run(root: Path, out: Path, tasks: tuple = study.base.TASKS) -> dict:
    """Check both arms before any assessment and resume immutable score records."""
    root, out = root.resolve(), out.resolve()
    if out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError("Keep training and assessment separate")
    lock, plan, records, costs = _verified(root, tasks)
    code = {
        p.name: content_hash(p.read_text())
        for p in (
            Path(__file__),
            *(
                Path(m.__file__)
                for m in (
                    receipts,
                    ledgers,
                    gates,
                    runner,
                    replay,
                    replay.forecast_decision,
                    replay.joint_forecast_score,
                    replay.review,
                    replay.review.prior,
                )
            ),
        )
    }
    work = {
        "totals": {k: _total(list(rows.values())) for k, rows in costs.items()},
        "labels": {
            label: {k: costs[k][label] for k in ARMS} for label in records["control"]
        },
    }
    changes = {}
    for label in records["control"]:
        before, after = (_describe(records[k][label][0]) for k in ARMS)
        if before != after:
            changes[label] = {"control": before, "adaptive": after}
    with _lock(out):
        binding = sealed_write(
            out / "plan.json",
            {
                "protocol": "adaptive-rehearsal-assessment-1",
                "lock": lock["artifact_sha256"],
                "training_only": True,
                "implementation": code,
                "work": content_hash(work),
            },
        )
        pin = binding["artifact_sha256"]
        cases = {}
        all_rows = {k: {} for k in ARMS}
        for name, case in plan["construction"]["cases"].items():
            cases[name], ledger = _case(
                out, pin, name, case, records, plan["policy"]["limit"]
            )
            for k in ARMS:
                all_rows[k].update({f"{name}/{e}": r for e, r in ledger[k].items()})
        return sealed_write(
            out / "summary.json",
            {
                "evaluation": pin,
                "training_only": True,
                "promotion": False,
                "cases": cases,
                "aggregate": _aggregate(cases, all_rows),
                "no_regression": not any(c["issues"] for c in cases.values()),
                "unassessed_tasks": [
                    n for n, c in cases.items() if not c["paired"][PAIR]["paired"]
                ],
                "work": work,
                "changes": changes,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.out)
    print(result["aggregate"]["arms"])
    print({n: c["issues"] for n, c in result["cases"].items()})
    print(result["artifact_sha256"])
