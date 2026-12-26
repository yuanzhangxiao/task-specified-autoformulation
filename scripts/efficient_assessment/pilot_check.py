"""Independent, read-only audit of a completed transfer pilot.

Require all committed rows before seeing outcomes. Rebuild training scales
and event identities directly from the public packets. Retain domain and
start failures even for controls that still have finite numerical scores.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, pstdev

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export, read

from . import protocol, transfer, witnesses

ARMS = ("pipeline", "linear", "persistence")


def check_curve(
    initial: dict[str, float], length: int, domains: dict[str, str], curve: dict
) -> dict:
    """Inspect the full declared curve before summarizing any event features."""
    if (
        not initial
        or not isinstance(curve, dict)
        or length < 2
        or set(initial) != set(domains)
        or set(curve) != set(initial)
    ):
        raise ValueError("Missing or unexpected forecast channels")
    issues = []
    violations = {}
    start_error = {}
    for target, first in initial.items():
        dom = domains[target]
        values = curve[target]
        if dom not in {
            "positive",
            "nonnegative",
            "signed",
            "unspecified",
            "unassessed",
        }:
            raise ValueError("Unknown sign restriction")
        if (
            not isinstance(values, list)
            or len(values) != length
            or any(
                type(x) not in (int, float) or not isfinite(x) for x in [first, *values]
            )
        ):
            raise ValueError("Expected a finite number at every clock tick")
        start_error[target] = abs(values[0] - first)
        if start_error[target]:
            issues.append("changed_start/" + target)
        violations[target] = sum(
            (dom == "positive" and x <= 0) or (dom == "nonnegative" and x < 0)
            for x in values
        )
        if violations[target]:
            issues.append("domain/" + target)
    return {"issues": issues, "violations": violations, "start_error": start_error}


def inspect_event(
    row: dict, request: dict, arm: dict, domains: dict, scales: dict
) -> dict:
    """Record a missing forecast explicitly, with no replacement or score."""
    target = row["targets"]
    start = {k: a[0] for k, a in target.items()}
    expected = {
        "time": row["time"],
        "inputs": row["inputs"],
        "initial": start,
        "auxiliaries": row["auxiliaries"],
        "covariates": row["covariates"],
    }
    if content_hash(request) != content_hash(expected):
        raise ValueError("Wrong schedule, changed start or additional observations")
    curve = arm["predicted"]
    if arm["status"] == "not_issued" and curve is None and arm.get("reason"):
        return {"nmse": None, "issues": ["not_issued"]}
    if arm["status"] != "forecast" or not curve:
        raise ValueError("Ambiguous forecast status")
    issues = check_curve(start, len(request["time"]), domains, curve)
    if set(target) != set(scales) or any(
        not isfinite(a) or a <= 0 for a in scales.values()
    ):
        raise ValueError("Scaling policy undefined for this target")
    scores = {}
    for k, observed in target.items():
        scores[k] = fmean(
            ((x - y) / scales[k]) ** 2
            for x, y in zip(curve[k][1:], observed[1:], strict=True)
        )
    return {**issues, "targets": scores, "nmse": fmean(scores.values())}


def _receipt(root: Path, path: str, meta: dict) -> dict:
    f = Path(path)
    if (
        f.is_absolute()
        or ".." in f.parts
        or f.parts[:1] != ("rows",)
        or (root / f).is_symlink()
    ):
        raise ValueError("Invalid prediction record path")
    if identity.sha(root / f) != meta["sha256"]:
        raise ValueError("Prediction digest mismatch")
    entry = identity.read(root / f, meta["checksum"])
    if any(entry[k] != meta[k] for k in ("system", "index", "fit", "event_id")):
        raise ValueError("Mislabelled prediction")
    return entry


def _positions(n: int, fit: str) -> tuple[list[int], list[int]]:
    if fit not in {"A", "B", "full"} or n % 2 or n < 2:
        raise ValueError("Unexpected training design")
    if fit == "full":
        return list(range(n)), list(range(n))
    j = int(fit == "B")
    return list(range(j, n, 2)), list(range(1 - j, n, 2))


def _issued(raw: dict, names: dict, arm: dict) -> None:
    """Check the entire exported curve, including numeric types, before scoring."""
    if "failed" in raw:
        if (
            "predicted" in raw
            or arm.get("predicted") is not None
            or arm.get("reason") != raw["failed"]
            or arm.get("status") != "not_issued"
        ):
            raise ValueError("Failure replaced or changed")
        return
    prediction = {names[k]: v for k, v in raw["predicted"].items()}
    if len(prediction) != len(raw["predicted"]) or content_hash(
        prediction
    ) != content_hash(arm["predicted"]):
        raise ValueError("Public row differs from original forecast")


def _provenance(row: dict, prediction: dict, controls: dict, receipt: dict) -> None:
    """Protect the distinction between a primary model, fallback and no model."""
    arm = row["arms"]["pipeline"]
    source = (
        prediction.get("method", "revision") if "failed" not in prediction else None
    )
    commit = row["commitments"]
    if (
        commit["method"] != receipt["method"]
        or commit["fit_receipt"] != receipt["fit"]
        or commit["numerical_record"] != content_hash(prediction)
        or commit["controls"] != content_hash(controls)
        or arm["fallback"] is not prediction.get("fallback")
        or arm["source"] != source
        or arm["model"] != prediction.get("model")
        or arm["revision"] != prediction.get("primary")
        or arm["graph"] != prediction.get("review")
    ):
        raise ValueError("Unverified route, fallback or model identity")


def _difference(
    arm: str, pair: list[dict], target: str, indices: list[int], actual: list[float]
) -> dict:
    """Compare the signed effect at fixed times, with no re-selection of extrema."""
    left, right = (r["arms"][arm] for r in pair)
    if any(a["status"] != "forecast" for a in (left, right)):
        return {"status": "missing"}
    if arm == "pipeline" and (
        left["fallback"] is not False
        or right["fallback"] is not False
        or not left["model"]
        or left["model"] != right["model"]
    ):
        return {"status": "no_common_primary"}
    x = left["predicted"][target]
    y = right["predicted"][target]
    predicted = [x[i] - y[i] for i in indices]
    if not all(isfinite(z) for z in predicted):
        raise ValueError("Nonfinite effect difference")
    match = all(
        (a > 0 and b > 0) or (a < 0 and b < 0)
        for a, b in zip(actual, predicted, strict=True)
    )
    return {"status": "compared", "predicted": predicted, "same_sign": match}


def replay(rows: list[dict], events: list[dict], diagnosis: dict) -> dict:
    """Replay the strongest previously chosen contrast for each supported clause."""
    mapping = {r["trajectory_id"]: i for i, r in enumerate(rows)}
    if len(mapping) != len(rows) or [e["index"] for e in events] != list(
        range(len(rows))
    ):
        raise ValueError("Need one full replay in the original event order")
    result = {}
    for clause, component in diagnosis["assessment"]["components"].items():
        k = component["strongest_index"]
        if k is None:
            result[clause] = {"status": "no_witness"}
            continue
        example = diagnosis["witnesses"][k]
        a, b = (mapping[x] for x in example["pair"])
        target = example["target"]
        left, right = rows[a], rows[b]
        if left["time"] != right["time"] or a == b:
            raise ValueError("Need a pair of events with identical clocks")
        if example["kind"] == "difference":
            times = [example["time"]]
            x, y = example["values"]
            actual = [x - y]
        elif example["kind"] == "order_reversal":
            times = list(example["time_min_max"])
            actual = list(example["left_minus_right"])
            if len(times) != 2 or not actual[0] < 0 < actual[1]:
                raise ValueError("Expected two opposite extrema")
        else:
            raise ValueError("Unknown contrast type")
        idx = [left["time"].index(t) for t in times]
        if actual != [
            left["targets"][target][i] - right["targets"][target][i] for i in idx
        ] or any(not isfinite(d) or d == 0 for d in actual):
            raise ValueError("Training comparison changed")
        result[clause] = {
            "status": "evaluated",
            "kind": example["kind"],
            "indices": [a, b],
            "times": times,
            "target": target,
            "observed": actual,
            "arms": {
                name: _difference(name, [events[a], events[b]], target, idx, actual)
                for name in ARMS
            },
        }
    return result


def review(root: Path, source: dict, index: dict) -> dict:
    """Independently recompute every post-initial score for this split protocol."""
    result = {}
    entries = {}
    manifest = identity.read(root / "scores/summary.json", index["scores"])
    score_config = identity.read(root / "scores/plan.json", manifest["plan"])
    issuance = identity.read(root / "issued/manifest.json", index["issuance"])
    if (
        score_config["issuance"] != index["issuance"]
        or issuance["tasks"].keys() != manifest["runs_map"].keys()
    ):
        raise ValueError("Scores did not use the complete issuance")
    for path, record in index["entries"].items():
        e = _receipt(root, path, record)
        key = e["packet"], e["fit"], e["index"]
        if key in entries or e["commitments"]["issuance"] != index["issuance"]:
            raise ValueError("Duplicate or uncommitted row")
        entries[key] = e
    for packet, info in sorted(source["packets"].items()):
        task, rows = transfer.packet(root / "intake", packet, info["files"])
        ids = [
            x["trajectory_id"]
            for x in read_seal(root / "intake" / packet / "train.json")["rows"]
        ]
        tag = info["files"]["proposer_prompt.txt"][:16]
        domains = task.domains
        for fit in ("A", "B", "full"):
            train, query = _positions(len(rows), fit)
            scales = {
                k: pstdev(x for i in train for x in rows[i]["targets"][k])
                for k in domains
            }
            name = f"{tag}/{fit}"
            pin = manifest["runs_map"][name]
            receipt = issuance["tasks"][name]
            numbered = identity.read(
                root / "issued" / name / "forecasts.json", receipt["forecast"]
            )
            fitted = identity.read(root / "receipts" / (name + ".json"), receipt["fit"])
            names = fitted["names"]
            if (
                len(numbered["predictions"]) != len(query)
                or len(numbered["controls"]) != len(query)
                or fitted["formal"] != task.model_dump(mode="json")
                or fitted["model"] != receipt["method"]
            ):
                raise ValueError("Unknown role mapping or incomplete forecasts")
            prior = identity.read(root / "scores" / name / "metrics.json", pin)[
                "report"
            ]
            batch = []
            cohort = []
            for slot, num in enumerate(query):
                e = entries.pop((packet, fit, num))
                cohort.append(e)
                _provenance(
                    e,
                    numbered["predictions"][slot],
                    numbered["controls"][slot],
                    receipt,
                )
                if (
                    e["fit_indices"] != train
                    or e["role"]
                    != (
                        "fit_replay" if fit == "full" else "omitted_training_prediction"
                    )
                    or e["numerical_to_public"] != names
                    or e["commitments"]["forecasts"] != receipt["forecast"]
                    or e["fit_event_ids"] != [ids[i] for i in train]
                    or e["commitments"]["source_packet"] != info["files"]["train.json"]
                    or e["commitments"]["metrics"] != pin
                    or e["event_id"] != ids[num]
                    or e["system"] != info["system"]
                    or e["slot"] != slot
                    or set(e["arms"]) != set(ARMS)
                    or prior["rows"][slot]["index"] != num
                ):
                    raise ValueError("Assignment or commitment mismatch")
                shift = any(
                    not min(rows[i]["targets"][k][0] for i in train)
                    <= x
                    <= max(rows[i]["targets"][k][0] for i in train)
                    for k, x in e["request"]["initial"].items()
                )
                record = {"index": num, "shift": shift}
                for arm in ARMS:
                    raw = (
                        numbered["predictions"][slot]
                        if arm == "pipeline"
                        else numbered["controls"][slot][arm]
                    )
                    _issued(raw, names, e["arms"][arm])
                    score = inspect_event(
                        rows[num], e["request"], e["arms"][arm], domains, scales
                    )
                    v, w = score["nmse"], prior["rows"][slot][arm]["nmse"]
                    if (v is None) != (w is None) or (
                        v is not None
                        and not isclose(v, w, rel_tol=1e-10, abs_tol=1e-13)
                    ):
                        raise ArithmeticError("Independent event score changed")
                    record[arm] = score
                record["fallback"] = e["arms"]["pipeline"]["fallback"]
                record["route"] = e["arms"]["pipeline"]["source"]
                batch.append(record)
            if name in result:
                raise ValueError("Ambiguous packet identity")
            result[name] = {"system": info["system"], "fit": fit, "events": batch}
            if fit == "full":
                diagnosis = witnesses.diagnostic(task, rows)
                result[name]["evidence_sha256"] = content_hash(diagnosis)
                result[name]["contrasts"] = replay(rows, cohort, diagnosis)
    if entries or result.keys() != manifest["runs_map"].keys():
        raise ValueError("Unexpected assessment records")
    return result


def run(root: Path, packet_sha: str, row_sha: str, dest: Path) -> dict:
    source = read(root / "intake.json", packet_sha)
    index = read(root / "rows.json", row_sha)
    config = {"name": "pilot_audit_1", "intake": packet_sha, "rows": row_sha}
    with _lock(dest):
        plan = locks.pin(
            dest,
            config,
            protocol.identity(
                ("pilot_check", "transfer", "witnesses"),
                ("graph_release/contrasts", "pathway_assessment/crossing"),
            ),
        )
        data = review(root, source, index)
        digest = export(
            dest / "results.json", {"plan": plan, "config": config, "runs": data}
        )
    return {
        "digest": digest,
        "runs": len(data),
        "events": dict(Counter(x["fit"] for x in data.values() for _ in x["events"])),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("packet_sha")
    p.add_argument("row_sha")
    p.add_argument("dest", type=Path)
    print(json.dumps(run(**vars(p.parse_args()))))
