"""Audit frozen parent and revision families on their original training events."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting, discovery_checks, structural_error
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import fitting_intake, run_candidate_revisions, run_public_cstr_discovery


@dataclass(frozen=True)
class Case:
    parent: str | None
    packet: dict
    spec: dict
    receipt: str
    nmse: float | None
    per_target: dict
    scales: dict | None
    predictions: dict[str, dict] | None


def _case(parent, packet, spec, record, row, upstream, settings) -> Case:
    """Check even candidates rejected before fitting, without requiring a refit."""
    r = record["result"]
    if (
        record["upstream"] != upstream
        or r["protocol"] != candidate_fitting.PROTOCOL
        or r["input_sha256"]
        != content_hash([packet["contract"], spec, packet["train"]])
        or any(r[k] != v for k, v in settings.items())
        or row["candidate_sha256"] != content_hash(spec)
        or row["nmse"] != r["nmse"]
        or (parent is not None and row["result_sha256"] != content_hash(r))
    ):
        raise ValueError("Changed candidate receipt")
    fit = r["fit"]
    if fit is None:
        if r["nmse"] is not None or r["per_target"]:
            raise ValueError("Unexpected scores for an unfitted candidate")
    elif (
        fit["status"] != "fitted"
        or fit["graph_sha256"] != content_hash(spec["graph"])
        or fit["formula_sha256"] != content_hash(spec["formula"])
        or any(
            c["trajectory_id"] != t["trajectory_id"]
            or c["time"] != t["time"]
            or c["observed"] != t["targets"]
            or c["predicted"].keys() != t["targets"].keys()
            or any(len(y) != len(t["time"]) for y in c["predicted"].values())
            for c, t in zip(r["curves"], packet["train"], strict=True)
        )
        or discovery_checks.error(r["curves"], fit["scales"])
        != (r["nmse"], r["per_target"])
    ):
        raise ValueError("Changed archived training scores or graph")
    return Case(
        parent,
        packet,
        spec,
        record["artifact_sha256"],
        r["nmse"],
        r["per_target"],
        fit["scales"] if fit else None,
        {c["trajectory_id"]: c["predicted"] for c in r["curves"]} if fit else None,
    )


def _code() -> str:
    """Bind the diagnostic and its data readers separately from other studies."""
    src = Path(solver.__file__).resolve().parents[1]
    files = (
        "research/event_span.py",
        "research/structural_error.py",
        "research/structural_span.py",
        "research/trajectory_function_fitting.py",
        "research/discovery_checks.py",
        "expressions/parser.py",
        "search/topology_compatibility.py",
        "search/requirement_feedback.py",
        "fitting/casadi_initializer.py",
        "rebuttal/prefit_replay.py",
        "staged_topology.py",
        "schemas/base.py",
    )
    return content_hash(
        [
            Path(__file__).read_text(),
            Path(run_public_cstr_discovery.__file__).read_text(),
            *[(src / f).read_text() for f in files],
        ]
    )


def _load(source: Path, revisions: Path) -> tuple[dict, dict[str, Case]]:
    """Authenticate the frozen menus, including parents that received no edits."""
    plan, summary = [sealed_read(source / f"{key}.json") for key in ("plan", "summary")]
    revision, frozen, trials = [
        sealed_read(revisions / f"{key}.json") for key in ("plan", "menu", "summary")
    ]
    if (
        plan["protocol"] != candidate_fitting.PROTOCOL
        or summary["training_only"] is not True
        or summary["plan"] != plan["artifact_sha256"]
        or revision["training_only"] is not True
        or revision["protocol"] != run_candidate_revisions.PROTOCOL
        or revision["upstream"] != plan["artifact_sha256"]
        or revision["settings"] != plan["settings"]
        or frozen["plan"] != revision["artifact_sha256"]
        or trials["menu"] != frozen["artifact_sha256"]
        or not plan["tasks"]
        or len(set(plan["tasks"])) != len(plan["tasks"])
        or not set(plan["tasks"]) <= fitting_intake.TASKS.keys()
    ):
        raise ValueError("Expected matching training-only plans")
    parents = {r["id"]: r for r in summary["rows"]}
    children = {r["id"]: r for r in trials["rows"]}
    cases = {}
    for task in plan["tasks"]:
        packet = sealed_read(source / f"{task}-input.json")
        if packet["artifact_sha256"] != plan["intake"][task] or set(packet) - {
            "artifact_sha256",
            "metadata",
            "train",
            "contract",
            "candidates",
        }:
            raise ValueError("Changed training intake")
        solver._rows(packet["train"], "train")
        for i, spec in enumerate(packet["candidates"]):
            label = f"{task}-{i:02}"
            record = sealed_read(source / f"{label}.json")
            key = content_hash([summary["plan"], task, i, spec])
            cases[label] = _case(
                None, packet, spec, record, parents[label], key, plan["settings"]
            )
            menu = sealed_read(revisions / "menu" / f"{label}.json")
            if (
                revision["parents"][label] != record["artifact_sha256"]
                or menu["upstream"] != frozen["plan"]
                or frozen["records"][label] != content_hash(menu["result"])
            ):
                raise ValueError("Changed revision menu or parent receipt")
            for option in menu["result"]["proposals"]:
                if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", option["name"]):
                    raise ValueError("Unsafe revision label")
                name = label + "-" + option["name"]
                if name in cases:
                    raise ValueError("Duplicate revision label")
                child = sealed_read(revisions / "fits" / f"{name}.json")
                key = content_hash([trials["menu"], name, option["spec"]])
                cases[name] = _case(
                    label,
                    packet,
                    option["spec"],
                    child,
                    children[name],
                    key,
                    plan["settings"],
                )
    for index, expected in ((summary, False), (trials, True)):
        if [k for k, c in cases.items() if bool(c.parent) == expected] != [
            r["id"] for r in index["rows"]
        ]:
            raise ValueError("Incomplete training roster")
    return {
        "protocol": "structural-error-audit-1",
        "source": _code(),
        "runtime": _runtime(),
        "training_only": True,
        "parents": summary["artifact_sha256"],
        "trials": trials["artifact_sha256"],
        "inputs": {k: v.receipt for k, v in cases.items()},
    }, cases


def _check_points(label: str, case: Case, report: dict) -> None:
    """Verify each contrast and compare its floor to that same sample set."""
    events = {r["trajectory_id"]: r for r in case.packet["train"]}
    for name, points in report["witnesses"].items():
        for point in points:
            i = point["index"]
            weights = point["weights"]
            if (
                i <= 0
                or not weights
                or sum(map(int, weights.values())) != 0
                or point["observed"]
                != {k: events[k]["targets"][name][i] for k in weights}
                or any(events[k]["time"][i] != point["time"] for k in weights)
            ):
                raise ValueError(f"Invalid witness for {label}")
            if case.predictions is not None:
                score = max(
                    abs(case.predictions[k][name][i] - y)
                    for k, y in point["observed"].items()
                )
                low = point["minimum_max_error"]
                if low > score and not math.isclose(
                    low, score, rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise ValueError(
                        f"Witness exceeds archived point error for {label}"
                    )


def _row(label: str, case: Case, report: dict) -> dict:
    """A bound above a recorded error is an audit discrepancy, never a revision."""
    floor = report["training_nmse_lower_bound"]
    gap = None
    _check_points(label, case, report)
    if case.nmse is not None:
        if case.scales.keys() != report["scales"].keys() or any(
            not math.isclose(v, report["scales"][n], rel_tol=1e-12)
            for n, v in case.scales.items()
        ):
            raise ValueError(f"Different fitting scales for {label}")
        for low, score in [
            (floor, case.nmse),
            *[(report["per_target"][k], v) for k, v in case.per_target.items()],
        ]:
            if low > score and not math.isclose(
                low, score, rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(f"Bound exceeds archived training error for {label}")
        gap = case.nmse - floor
    return {
        "id": label,
        "parent": case.parent,
        "status": report["status"],
        "mean_excluded": report["mean_excluded"],
        "pointwise_excluded": report["pointwise_excluded"],
        "action": structural_error.feedback(report)["action"],
        "training_nmse_lower_bound": floor,
        "per_target": report["per_target"],
        "fitted_nmse": case.nmse,
        "fitted_per_target": case.per_target,
        "fitted_minus_bound": gap,
        "result_sha256": content_hash(report),
    }


def run(source: Path, revisions: Path, root: Path) -> dict:
    """Checkpoint each graph with no optimizer, proposer or evaluation split."""
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in (source, revisions)
    ):
        raise ValueError("Use a separate audit destination")
    with _lock(root):
        identity, cases = _load(source, revisions)
        plan = sealed_write(root / "plan.json", identity)
        rows = []
        for label, case in cases.items():
            result = run_public_cstr_discovery.checkpoint(
                root / "records",
                label,
                content_hash([plan["artifact_sha256"], label]),
                partial(
                    structural_error.assess,
                    case.packet["contract"],
                    case.spec,
                    case.packet["train"],
                ),
            )
            rows.append(_row(label, case, result))
        if _load(source, revisions)[0] != identity:
            raise ValueError("Changed structural audit sources")
        return sealed_write(
            root / "summary.json",
            {"plan": plan["artifact_sha256"], "training_only": True, "rows": rows},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "revisions", "root"):
        parser.add_argument("--" + arg, type=Path, required=True)
    report = run(**vars(parser.parse_args()))
    print(
        json.dumps(
            {"rows": len(report["rows"]), "summary_sha256": report["artifact_sha256"]}
        )
    )
