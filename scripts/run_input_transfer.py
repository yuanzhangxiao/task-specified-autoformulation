"""Test a common repair on natural omissions and blinded removal controls."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_input_revision as common
from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import input_removal_control as controls
from autoformalism.staged_topology import content_hash
from scripts import run_staged_fitting as original
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/common-input-transfer-20261212-v2")


def _source() -> dict:
    """Check all shared numerical dependencies plus the new components."""
    return original._identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            *(Path(m.__file__) for m in (common, edits, controls)),
        )
    }


def _panels(source: Path, folder: Path):
    settings, panels, rows = original.inputs(folder)
    old = sealed_read(source / "plan.json")
    frozen = sealed_read(source / "frozen.json")
    if (
        old["artifact_sha256"] != content_hash(settings)
        or frozen["plan"] != old["artifact_sha256"]
    ):
        raise ValueError("Different original fit plan")
    jobs = {}
    seen = set()
    for panel, packet in sorted(panels.items()):
        task = packet["task"]
        train = [r for r in rows[task] if r["trajectory_id"] in packet["fit_ids"]]
        leaders = []
        for item in packet["candidates"]:
            key = item["id"]
            receipt = sealed_read(source / "fits" / f"{key}.json")
            result = receipt["result"]
            seen.add(key)
            if (
                frozen["fits"][key] != receipt["artifact_sha256"]
                or receipt["upstream"] != content_hash([old["artifact_sha256"], key])
                or result["fit_ids"] != packet["fit_ids"]
            ):
                raise ValueError("Fitting receipt changed")
            arm = result["arms"].get("pooled", {})
            support = common.inventory(item["spec"], train)
            context = {
                "panel": panel,
                "task": task,
                "parent_id": key,
                "spec": item["spec"],
                "fit": arm.get("fit"),
                "reasons": arm.get("audit", {}).get("reasons", ["no reliable fit"]),
            }
            if support["unused_inputs"]:
                jobs[key] = context | {"kind": "natural"}
            elif arm.get("eligible"):
                leaders.append((arm["audit"]["nmse"], key, context))
        if leaders:
            _, key, leader = min(leaders)
            for i, driver in enumerate(sorted(train[0]["inputs"])):
                levels = {r["inputs"][driver][0] for r in train}
                if len(levels) != 1:
                    raise ValueError("Control requires a common starting value")
                jobs[f"{key}-control-{i}"] = leader | {
                    "kind": "control",
                    "clamp": driver,
                    "level": levels.pop(),
                }
    if seen != frozen["fits"].keys():
        raise ValueError("Expected all fitting receipts")
    return jobs, settings, rows, frozen["artifact_sha256"]


def _rank(attempts: dict, target: str | None) -> str | None:
    """The selection order is fixed before evaluation of omitted events."""
    order = [
        (
            len(a["spec"]["revision"]["free"]),
            a["audit"]["targets"][target]["error_sd"],
            form,
        )
        for form, a in attempts.items()
        if not a["audit"]["reasons"]
    ]
    return min(order)[-1] if order else None


def _run_case(case: dict, rows: list[dict], contract: dict) -> dict:
    """An existing parent is required. Omitted events never enter this function."""
    old, fit = case["spec"], case["fit"]
    meta = {k: v for k, v in case.items() if k not in ("spec", "fit", "reasons")}
    result = meta | {
        "selected": None,
        "attempts": {},
        "fit_ids": [r["trajectory_id"] for r in rows],
    }
    if not fit or case["reasons"]:
        return result | {"reason": "unqualified parent", "problems": case["reasons"]}
    # Remove exactly one driver from the best complete fit for each control.
    # Neither the identity of that driver nor the intact model goes to nominate.
    if "clamp" in case:
        parent = controls.remove_driver(old, fit, case["clamp"], case["level"])
    else:
        parent = old | {"formula": old["formula"] | {"parameters": fit["parameters"]}}
    before = checks.replay(
        parent, parent["formula"] | {"scales": fit["scales"]}, rows, "train", contract
    )
    before["scales"] = fit["scales"]
    finding = common.nominate(parent, rows, replay=before)
    candidates = finding.pop("candidates")
    if "clamp" in case and finding["driver"] != case["clamp"]:
        raise ValueError("Control lost an unexpected set of inputs")
    result.update(
        parent=parent,
        scales=fit["scales"],
        before=before["nmse"],
        finding=finding,
        replay_problems=before["reasons"],
    )
    if not candidates:
        return result | {"reason": finding["reason"]}
    for child in candidates:
        pre = checks.preflight(contract, child, rows)
        revised = None
        audit = {"reasons": pre["reasons"]}
        if not pre["reasons"]:
            revised = edits.fit_edit(
                child,
                {
                    "scales": fit["scales"],
                    "parameters": parent["formula"]["parameters"],
                },
                finding["pairs"],
                rows,
            )
            if revised["status"] == "fitted":
                audit = edits.validate_edit(
                    contract, child, revised, finding, before, rows
                )
            else:
                audit = {"reasons": ["failed optimization"]}
        result["attempts"][child["revision"]["form"]] = {
            "spec": child,
            "fit": revised,
            "audit": audit,
            "preflight": pre,
        }
    selected = _rank(result["attempts"], finding["target"])
    return result | {
        "selected": selected,
        "reason": "passed" if selected else "no adequate repair",
    }


def _job(args: tuple) -> tuple:
    root, digest, key, case, rows, contract = args
    result = checkpoint(
        root / "cases",
        key,
        content_hash([digest, key]),
        partial(_run_case, case, rows, contract),
    )
    print(key, result["reason"], result["selected"], flush=True)
    return key, sealed_read(root / "cases" / f"{key}.json")["artifact_sha256"]


def _score(case, original_case, held, contract):
    """Only read omitted trajectories after every choice has been frozen."""
    if not case["selected"]:
        return {}
    if set(case["fit_ids"]) & {r["trajectory_id"] for r in held}:
        raise ValueError("Overlapping fitting and evaluation events")
    choice = case["attempts"][case["selected"]]
    parent = case["parent"]
    scores = {}
    for label, spec, fit in [
        ("original", original_case["spec"], original_case["fit"]),
        (
            "before",
            parent,
            {"parameters": parent["formula"]["parameters"], "scales": case["scales"]},
        ),
        ("after", choice["spec"], choice["fit"]),
    ]:
        report = checks.replay(spec, fit, held, "train", contract)
        scores[label] = {k: report[k] for k in ("nmse", "per_target", "reasons")}
        if not report["reasons"]:
            scores[label]["events"] = {
                c["trajectory_id"]: checks.error([c], case["scales"])[0]
                for c in report["curves"]
            }
    f = case["finding"]
    scores["changed_input_events"] = [
        r["trajectory_id"]
        for r in held
        if any(x != f["baseline"] for x in r["inputs"][f["driver"]])
    ]
    return scores


def _handoff(root: Path, frozen: dict, setup: dict, tasks: dict) -> None:
    """Export only accepted natural repairs at fitted starts, before scoring."""
    warm = {}
    for key, digest in frozen["cases"].items():
        receipt = sealed_read(root / "cases" / f"{key}.json")
        if receipt["artifact_sha256"] != digest:
            raise ValueError("Changed fitting evidence")
        case = receipt["result"]
        form = case["selected"]
        if not form or case["kind"] != "natural":
            continue
        attempt = case["attempts"][form]
        if attempt["audit"]["reasons"]:
            raise ValueError("Unqualified repair selected")
        spec = attempt["spec"]
        fitted = spec | {
            "formula": spec["formula"] | {"parameters": attempt["fit"]["parameters"]}
        }
        rows = [r for r in tasks[case["task"]] if r["trajectory_id"] in case["fit_ids"]]
        contract = setup["contracts"][case["task"]]
        if (
            [r["trajectory_id"] for r in rows] != case["fit_ids"]
            or set(case["fit_ids"]) & set(setup["omitted"][case["panel"]])
            or checks.preflight(contract, fitted, rows)["reasons"]
        ):
            raise ValueError("Unsafe refit panel")
        warm[key] = {
            "spec": fitted,
            "panel": case["panel"],
            "task": case["task"],
            "parent_id": case["parent_id"],
            "fit_ids": case["fit_ids"],
            "fit_data_sha256": content_hash(rows),
            "contract": contract,
            "pairs": case["finding"]["pairs"],
            "source": digest,
        }
    sealed_write(
        root / "warm-starts.json",
        {
            "protocol": "calibrated-natural-revisions-1",
            "frozen": frozen["artifact_sha256"],
            "models": warm,
        },
    )


def run(root: Path, source: Path, folder: Path, workers: int) -> dict:
    """Verify, checkpoint by panel and parent, freeze all choices, then evaluate."""
    if not 1 <= workers <= 12:
        raise ValueError("Expected 1 to 12 workers")
    with _lock(root):
        cases, setup, tasks, digest = _panels(source, folder)
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "common-input-transfer-1",
                "source": _source(),
                "fits": digest,
                "cases": {k: content_hash(c) for k, c in cases.items()},
                "policy": edits.POLICY,
                "forms": list(edits.FORMS),
                "parent": "audited pooled incumbent ignoring unused inputs",
                "control": "best complete pooled per panel, clamp one input at a time",
                "ranking": "fewest new parameters then normalized error then form",
            },
        )
        jobs = []
        for key, case in cases.items():
            omitted = setup["omitted"][case["panel"]]
            train = [
                r for r in tasks[case["task"]] if r["trajectory_id"] not in omitted
            ]
            if (root / "frozen.json").exists() and not (
                root / "cases" / f"{key}.json"
            ).exists():
                raise ValueError("Missing frozen case")
            jobs.append(
                (
                    root,
                    plan["artifact_sha256"],
                    key,
                    case,
                    train,
                    setup["contracts"][case["task"]],
                )
            )
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                outputs = dict(pool.map(_job, jobs))
        else:
            outputs = dict(map(_job, jobs))
        if plan["source"] != _source():
            raise ValueError("Source changed during training")
        frozen = sealed_write(
            root / "frozen.json", {"plan": plan["artifact_sha256"], "cases": outputs}
        )
        _handoff(root, frozen, setup, tasks)
        entries = {}
        for key, original_case in cases.items():
            record = sealed_read(root / "cases" / f"{key}.json")
            if record["artifact_sha256"] != outputs[key]:
                raise ValueError("Changed receipt")
            case = record["result"]
            omitted = setup["omitted"][case["panel"]]
            held = [r for r in tasks[case["task"]] if r["trajectory_id"] in omitted]
            scores = _score(case, original_case, held, setup["contracts"][case["task"]])
            entries[key] = {
                k: v
                for k, v in case.items()
                if k not in ("scales", "parent", "attempts")
            } | {
                "attempts": {
                    form: {
                        "reasons": v["audit"]["reasons"],
                        "nmse": v["audit"].get("nmse"),
                        "calls": (v["fit"] or {}).get("evaluations", 0),
                        "score": v["audit"]
                        .get("targets", {})
                        .get(case["finding"]["target"], {})
                        .get("error_sd"),
                    }
                    for form, v in case["attempts"].items()
                },
                "omitted": scores,
            }
        return sealed_write(
            root / "summary.json",
            {"frozen": frozen["artifact_sha256"], "results": entries},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=original.ROOT)
    parser.add_argument("--panels", type=Path, default=original.PANELS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(run(args.root, args.source, args.panels, args.workers)["artifact_sha256"])
