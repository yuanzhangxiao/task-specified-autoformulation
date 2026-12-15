"""Run the paired training-only disposal comparison and verify all event limits."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.research import readout_extensions as ext
from scripts import compare_readout_transfer as prior
from scripts import prepare_protected_readout as intake
from scripts import readout_transfer_screen as s

f = s.f
policy = intake.policy


def verify_events(review: dict, expected: list, ids: list, caps: np.ndarray) -> dict:
    """Reject aggregate agreement masking misaligned or over-budget events."""
    events = review["event_targets"]
    if set(events) != set(ids) or len(events) != len(ids):
        raise ValueError("Unmatched event losses")
    losses = np.array([events[k]["U"] for k in ids])
    if (
        caps.shape != losses.shape
        or len(expected) != len(ids)
        or not np.isfinite([losses, caps]).all()
        or not np.allclose(losses, expected, rtol=0, atol=policy.TOLERANCE)
    ):
        raise ValueError("Profile and event replay differ")
    return {
        "U": dict(zip(ids, losses.tolist(), strict=True)),
        "over_cap": [
            k
            for k, err in zip(ids, losses - caps, strict=True)
            if err > policy.TOLERANCE
        ],
    }


def _fit(case, shot, table, proposals, mode, budget):
    (e, params, extra, total), *_ = s.branch(case, shot)
    ids = [r.trajectory_id for r in e.rows]
    caps = policy.tighten(ids, total, budget, mode)
    fits = ext.extend(e, params, extra, caps, table, proposals)
    return {"ids": ids, "caps": caps.tolist(), "fits": fits}


def _job(job):
    root, signature, name, start, case, shot, table, batch, mode, arm, budget = job
    label = f"{name}-{start}-{mode}-{arm}"
    digest = f.content_hash([signature, label, batch])
    record = f.checkpoint(
        root / "profiles",
        label,
        digest,
        partial(_fit, case, shot, table, batch, mode, budget),
    )
    outcomes = {}
    for key, fit in record["fits"].items():
        if fit["attempts"] != 25:
            raise ValueError("Partial lag grid")
        row = {k: fit[k] for k in ("terms", "attempts", "inactive", "unresolved")}
        if fit["best"] is not None:
            best = fit["best"]
            path = label + "-" + key
            review = f.checkpoint(
                root / "reviews",
                path,
                f.content_hash([digest, fit]),
                partial(s.review, case, shot, fit["spec"], best),
            )
            row.update(
                path=path,
                review_hash=f.content_hash(review),
                tau=best["tau"],
                gains=best["gains"],
                issues=review["issues"],
            )
            if review["curves"]:
                check = verify_events(
                    review, best["per_event"], record["ids"], np.asarray(record["caps"])
                )
                initial = review["initial"]
                row.update(
                    check,
                    per_target=review["per_target"],
                    overall=review["nmse"],
                    sign=review["sign"]["status"],
                    initial_misses=initial["margin_misses"],
                    pairs=initial["pairs"],
                    infusion=review["infusion"],
                    upstream_gap=review["upstream_gap"],
                )
                row["eligible"] = not (
                    check["over_cap"]
                    or initial["margin_misses"]
                    or "event" in review["issues"]
                    or review["upstream_gap"] > 1e-8
                )
        outcomes[key] = row
    print(
        label,
        sum(bool(r.get("eligible")) for r in outcomes.values()),
        "verified",
        flush=True,
    )
    return (name, mode, start, arm), outcomes


def score(reference: dict, rows: dict, ledger: dict, recipe: dict) -> dict:
    """Select a common expression on two starts. Fallback stays distinct from a win."""
    first, second = (rows[k] for k in f.STARTS)
    if first.keys() != second.keys():
        raise ValueError("Different start menus")
    base = max(v["per_target"]["U"] for v in reference.values())
    costs = {"reference": base}
    records = {}
    for key, opt in first.items():
        if opt["terms"] != second[key]["terms"]:
            raise ValueError("Different term sets")
        trials = {start: opts[key] for start, opts in rows.items()}
        record = records[key] = {"terms": opt["terms"], "starts": trials, "worst": None}
        if not all(r.get("eligible") for r in trials.values()):
            continue
        record["worst"] = costs[key] = max(
            r["per_target"]["U"] for r in trials.values()
        )
        record["regressions_both_starts"] = [
            event
            for event in sorted(recipe["doses"])
            if all(
                trials[start]["U"][event]
                > recipe["limits"][start]["nmse"][event] + policy.TOLERANCE
                for start in f.STARTS
            )
        ]
    arms = {}
    for arm, slots in ledger.items():
        keys = [r["key"] for r in slots if r["status"] == "accepted"]
        eligible = [k for k in keys if k in costs]
        winner = min(
            [k for k in ("reference", "square", *eligible) if k in costs], key=costs.get
        )
        arms[arm] = {
            "choice_including_controls": winner,
            "worst_including_controls": costs[winner],
            "best_new": min(eligible, key=costs.get) if eligible else None,
            "best_new_worst": min((costs[k] for k in eligible), default=None),
            "charged_lag_profiles": 50 * len(keys),
            "status": "missing_response"
            if all(r["status"] == "missing_response" for r in slots)
            else "paired"
            if eligible
            else "no_paired_fit",
        }
    return {"reference_worst": base, "candidates": records, "arms": arms}


def _code():
    paths = [Path(__file__), Path(ext.__file__), Path(prior.__file__)]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _run(root, workers, plan, source, deterministic_only):
    cases, shots, parents, tables, previous = source
    shared = f.sealed_write(
        root / "policy.json", {"plan": plan["artifact_sha256"], "code": _code()}
    )
    signature = shared["artifact_sha256"]
    calls, replies = ({}, {}) if deterministic_only else prior._receipts(root, plan)
    experiment = (
        shared
        if deterministic_only
        else f.sealed_write(
            root / "inference.json",
            {
                "policy": signature,
                "calls": calls,
                "response_hash": f.content_hash(replies),
            },
        )
    )
    jobs = []
    output = {}
    for name, recipe in plan["parents"].items():
        if "abstained" in recipe:
            output[name] = recipe
            continue
        proposals, ledger = policy.register(recipe, replies.get(recipe["request"]))
        if deterministic_only:
            del ledger["gpt_oss"]
        output[name] = {
            "slots": ledger,
            "diagnostic_only": recipe["diagnostic_only"],
            "upstream_issues": parents[name]["upstream"]["issues"],
            "promoted": False,
        }
        for arm, slots in ledger.items():
            batch = {
                r["key"]: proposals[r["key"]]
                for r in slots
                if r["status"] == "accepted" and not r["shared"]
            }
            if arm == "deterministic":
                batch = {"square": proposals["square"], **batch}
            if not batch:
                continue
            key = signature if arm == "deterministic" else experiment["artifact_sha256"]
            for start, table in zip(
                f.STARTS, s.screens(tables, name, "common"), strict=True
            ):
                for mode in policy.MODES:
                    jobs.append(
                        (
                            root,
                            key,
                            name,
                            start,
                            cases[name],
                            shots[name][start],
                            table,
                            batch,
                            mode,
                            arm,
                            recipe["limits"][start],
                        )
                    )
    with ProcessPoolExecutor(workers) as pool:
        fits = dict(pool.map(_job, jobs))
    for name, report in output.items():
        if "abstained" in report:
            continue
        for mode in policy.MODES:
            rows = {
                start: {
                    k: r
                    for arm in report["slots"]
                    for k, r in fits.get((name, mode, start, arm), {}).items()
                }
                for start in f.STARTS
            }
            report[mode] = score(
                parents[name]["common"]["starts"],
                rows,
                report["slots"],
                plan["parents"][name],
            )
        control = report["original"]["candidates"]["square"]
        old = previous[name]
        square = old["candidates"][old["arms"]["deterministic"]["selected"]]
        if (
            control["terms"] != square["terms"]
            or control["worst"] is None
            or any(
                abs(
                    control["starts"][k]["per_target"]["U"]
                    - square["starts"][k]["per_target"]["U"]
                )
                > 1e-9
                for k in f.STARTS
            )
        ):
            raise ValueError(
                "Unrestricted square does not reproduce the previous results"
            )
    if shared["code"] != _code() or (
        not deterministic_only and (calls, replies) != prior._receipts(root, plan)
    ):
        raise ValueError("Experiment inputs changed")
    return f.sealed_write(
        root / ("deterministic.json" if deterministic_only else "summary.json"),
        {
            "experiment": experiment["artifact_sha256"],
            "parents": output,
            "scope": "training-only conditional readout fitting",
            "decision_mode": "protected",
        },
    )


def run(root: Path, workers: int, deterministic_only: bool = False) -> dict:
    """Recompute requests and verify historical receipts on every resume."""
    if not 1 <= workers <= 6:
        raise ValueError("Use one to six workers")
    plan = intake.prepare(root)
    source = intake.source()
    with f._lock(root):
        return _run(root, workers, plan, source, deterministic_only)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=intake.ROOT)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--deterministic-only", action="store_true")
    args = cli.parse_args()
    print(run(args.root, args.workers, args.deterministic_only)["artifact_sha256"])
