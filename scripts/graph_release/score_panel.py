"""Verify all training-only decisions, then score the frozen graph release.

Check public *values* as well as prompt and trajectory IDs. Two presentations
can have identical text and identifiers but different training measurements.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    forecast_decision,
    orion_panel,
    orion_signed_panel,
    score_matched_revisions,
)

from . import locks, panel, pipeline, protected, release, replay


def _verify_protected(source: Path, paths: list[Path]) -> tuple[dict, dict]:
    plan = sealed_read(source / "plan.json")
    locked = sealed_read(source / "locked.json")
    if (
        not plan["training_only"]
        or plan["code"] != panel.code()
        or plan["config"] != panel.manifest(paths)
    ):
        raise ValueError("Different panel or training policy")
    actual = panel.verify(source, plan["config"], plan["artifact_sha256"])
    if actual | {"artifact_sha256": content_hash(actual)} != locked:
        raise ValueError("Stale or incomplete protected lock")
    return plan, locked


def _signed(signed: Path, plan: dict) -> tuple[dict, dict]:
    pin, entries = orion_signed_panel._index(signed)
    locked = sealed_read(signed / "locked.json")
    if (
        pin["prior"] != plan["artifact_sha256"]
        or not pin["training_only"]
        or locked["plan"] != pin["artifact_sha256"]
        or locked["choices"].keys() != entries.keys()
    ):
        raise ValueError("Signed and protected plans differ")
    exports = {}
    for key, (_, expected) in entries.items():
        case, fold = key.split("/")
        spec = plan["config"][case]["folds"][fold]
        if key != f"{case}/{fold}" or any(expected[k] != v for k, v in spec.items()):
            raise ValueError("Wrong public signed split")
        result = orion_signed_panel._read(signed / key, expected, pin)
        if result["artifact_sha256"] != locked["choices"][key]:
            raise ValueError("Signed decision differs")
        exports[key] = result
    return locked, exports


def decisions(path: Path, case: dict, source: Path, supplement: dict) -> dict:
    """Use the frozen dispatcher on each fitting complement only."""
    text, rows = panel.data(path)
    decisions = {}
    for fold, spec in case["folds"].items():
        train = [r for r in rows if r["trajectory_id"] not in spec["omit"]]
        key = f"{path.name}/{fold}"
        initial = sealed_read(source / key / "export.json")
        engine = release.route(text, train)
        if (
            engine not in ("signed", "protected")
            or (engine == "signed") != (key in supplement)
            or (
                engine == "signed"
                and (
                    initial["route"] != "abstain"
                    or initial["reason"] != "unsupported_target_domain"
                )
            )
        ):
            raise ValueError("Refuse outcome-dependent rerouting")
        choice = supplement.get(key, initial)
        if (
            choice["engine"] != engine
            or choice["public"] != content_hash([text, train])
            or choice["public"] != spec["public"]
            or bool(choice["model"]) != (choice["route"] != "abstain")
        ):
            raise ValueError("Different training complement or dispatch")
        if choice["model"] is not None:
            check = protected.review(choice["model"], train)
            if not check["admissible"] or locks.plain(check) != choice["graph_review"]:
                raise ValueError("Effective graph no longer admissible")
        decisions[fold] = choice
    return decisions


def _match(text: str, rows: list[dict], case: dict, study: dict) -> bool:
    """Assert the entire training panel before pairing individual forecasts."""
    groups = case["folds"]
    if (
        content_hash(text) != study["prompt"]
        or content_hash(rows) != study["folds"]["full"]["sha256"]
    ):
        return False
    if groups.keys() != study["folds"].keys():
        raise ValueError("Matched panels have different fold definitions")
    for key, spec in groups.items():
        ref = study["folds"][key]
        train = [r for r in rows if r["trajectory_id"] not in spec["omit"]]
        if (
            spec["omit"] != ref["hold"]
            or content_hash(train) != ref["sha256"]
            or content_hash([text, train]) != spec["public"]
        ):
            raise ValueError("Mismatch within paired study")
    return True


def comparative(reference: Path, plan: dict, paths: list[Path]) -> tuple[str, dict]:
    """Reuse the sealed Orion study. Do not touch its output files."""
    study, joint = orion_panel._plans(reference)
    lock, previous = orion_panel._choices(reference, study, joint)
    summary = sealed_read(reference / "summary.json")
    if (
        not summary["training_only"]
        or summary["locked"] != lock
        or summary["cases"].keys() != study["cases"].keys()
        or study["policy"]["max_parents"] != protected.POLICY["parents"]
        or study["policy"]["calls_per_start"] != protected.POLICY["calls"]
    ):
        raise ValueError("Incompatible reference")
    seen = set()
    result = {}
    for p in paths:
        case = plan["config"][p.name]
        label = case["label"]
        if label not in study["cases"]:
            continue
        text, rows = panel.data(p)
        if not _match(text, rows, case, study["cases"][label]):
            continue
        if label in seen:
            raise ValueError("Redundant reference panel")
        seen.add(label)
        details = summary["cases"][label]
        ref = details["events"]["recovery"]
        for fold, spec in case["folds"].items():
            expected = previous[f"{label}/{fold}"]
            if details["fits"][fold]["recovery"] != expected["route"]:
                raise ValueError("Changed reference choice")
            if not spec["omit"]:
                continue
            scores = sealed_read(reference / "scores" / label / fold / "recovery.json")
            if (
                scores["locked"] != lock
                or [q["event"] for q in scores["rows"]] != spec["omit"]
            ):
                raise ValueError("Stale reference score")
            for item in scores["rows"]:
                if ref[item["event"]] != {
                    k: v
                    for k, v in item.items()
                    if k not in ("observed", "predicted", "time")
                }:
                    raise ValueError("Reference summary differs from its event ledger")
        result[p.name] = {
            "stats": details["stats"]["recovery"],
            "events": ref,
            "work": {k: v["cost"]["work"] for k, v in details["fits"].items()},
        }
    if seen != study["cases"].keys():
        raise ValueError("Missing matched comparison")
    return summary["artifact_sha256"], result


def _report(case: dict, choices: dict, rows: list[dict], previous: dict | None) -> dict:
    ledger = {}
    fits = {}
    for fold, spec in case["folds"].items():
        chosen = choices[fold]
        fits[fold] = {
            k: chosen[k]
            for k in (
                "artifact_sha256",
                "route",
                "stage",
                "reason",
                "work",
                "engine",
                "graph_review",
            )
        }
        if not spec["omit"]:
            continue
        call = partial(release.forecast, chosen)
        for row in rows:
            key = row["trajectory_id"]
            if key in spec["omit"]:
                if key in ledger:
                    raise ValueError("Event scored twice")
                if chosen["route"] == "abstain":
                    item = {
                        "event": key,
                        "status": "abstained",
                        "route": "abstain",
                        "reason": chosen["reason"],
                    }
                else:
                    item = replay.score(
                        row, chosen["route"], chosen["model"]["fit"]["scales"], call
                    )
                ledger[key] = item | {"fold": fold}
    if ledger.keys() != {r["trajectory_id"] for r in rows}:
        raise ValueError("Incomplete ledger")
    records = [ledger[k] for k in sorted(ledger)]
    stats = forecast_decision.summarize(records, choices["full"]["model"] is not None)
    counters = Counter(q["status"] for q in records)
    return {
        "events": ledger,
        "fits": fits,
        "stats": stats
        | {"failed": counters["failed"], "abstained": counters["abstained"]},
        "comparison": None
        if previous is None
        else {
            "prior": previous["stats"],
            "work": previous["work"],
            "paired": score_matched_revisions._paired(previous["events"], ledger),
        },
    }


def total(reports: dict) -> dict:
    """Summaries of coverage, complete-case accuracy and conditional scores."""
    events = [r for case in reports.values() for r in case["events"].values()]
    stats = [case["stats"] for case in reports.values()]
    issued = [r["nmse"] for r in events if r["status"] == "forecast"]
    complete = [t["nmse"] for t in stats if t["nmse"] is not None]
    return {
        "panels": len(reports),
        "complete": len(complete),
        "full_exports": sum(t["full"] for t in stats),
        "full_routes": dict(
            Counter(case["fits"]["full"]["route"] for case in reports.values())
        ),
        "passed": sum(t["passed"] for t in stats),
        "per_target_passed": sum(t["per_target_passed"] for t in stats),
        "expected": len(events),
        "issued": len(issued),
        "warnings": sum(t["warnings"] for t in stats),
        "failed": sum(t["failed"] for t in stats),
        "abstained": sum(t["abstained"] for t in stats),
        "conditional_event_mean": fmean(issued) if issued else None,
        "complete_panel_mean": fmean(complete) if complete else None,
    }


def _code():
    return {
        "entry": locks.revision("score_panel", "replay"),
        "pipeline": pipeline.implementation(),
        "signed": orion_signed_panel._code(),
        "comparison": orion_panel._scoring_identity(),
    }


def run(
    root: Path, source: Path, signed: Path, reference: Path, paths: list[Path]
) -> dict:
    with _lock(root):
        code = _code()
        plan, locked = _verify_protected(source, paths)
        extra, exports = _signed(signed, plan)
        cases = plan["config"]
        frozen = {p.name: decisions(p, cases[p.name], source, exports) for p in paths}
        pin = locks.pin(
            root,
            {
                "protected": locked["artifact_sha256"],
                "signed": extra["artifact_sha256"],
                "reference": sealed_read(reference / "locked.json")["artifact_sha256"],
                "dispatch": {
                    n: {f: q["artifact_sha256"] for f, q in ds.items()}
                    for n, ds in frozen.items()
                },
            },
            code,
        )
        ref_id, before = comparative(reference, plan, paths)
        reports = {}
        for p in paths:
            name = p.name
            _, rows = panel.data(p)
            score = partial(_report, cases[name], frozen[name], rows, before.get(name))
            reports[name] = locks.stage(
                root / "scores", name, content_hash([pin, name, ref_id]), score
            )
        if _code() != code or panel.manifest(paths) != cases:
            raise ValueError("Inputs changed during evaluation")
        base = {}
        for name, value in reports.items():
            first = {
                f: sealed_read(source / name / f / "export.json") for f in value["fits"]
            }
            if not any(q["engine"] == "signed" for q in value["fits"].values()):
                base[name] = value
            else:
                _, rows = panel.data(next(p for p in paths if p.name == name))
                base[name] = _report(cases[name], first, rows, None)
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "training_only": True,
                "cases": reports,
                "matched": sorted(before),
                "prior_to_signed": total(base),
                "total": total(reports),
                "reference": ref_id,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--protected", type=Path, required=True)
    cli.add_argument("--signed", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    result = run(args.root, args.protected, args.signed, args.reference, args.paths)
    print(result["prior_to_signed"], result["total"], result["artifact_sha256"])
