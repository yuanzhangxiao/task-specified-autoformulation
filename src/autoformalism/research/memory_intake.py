"""Bind the two temperature-memory comparisons to their sealed training fits."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts.candidate_revisions import propose


def _row(summary: dict, label: str) -> dict:
    matches = [r for r in summary["rows"] if r["id"] == label]
    if len(matches) != 1:
        raise ValueError(f"Expected one summary record for {label}")
    return matches[0]


def _check_fit(packet: dict, spec: dict, result: dict, settings: dict) -> None:
    """Verify the selected fit and both pooled checkpoints for this exact graph."""
    contract, train = packet["contract"], packet["train"]
    fit = result["fit"]
    support = fitting.analyze_support(contract, spec, train)
    if (
        result["protocol"] != fitting.PROTOCOL
        or result["input_sha256"] != content_hash([contract, spec, train])
        or any(result[k] != v for k, v in settings.items())
        or result["support"] != support
        or not fit
        or fit["status"] != "fitted"
        or fit["graph_sha256"] != content_hash(spec["graph"])
        or fit["formula_sha256"] != content_hash(spec["formula"])
    ):
        raise ValueError("Fit differs from the training graph, formula or settings")
    attempts = result["attempts"]
    pooled = [a for a in attempts if a["stage"] == "pooled"]
    selected = [
        a
        for a in attempts
        if {"stage": a["stage"], "start": a["start"]} == result["selected"]
    ]
    if (
        len(result["starts"]) != 2
        or result["starts"][0] != spec["formula"]["parameters"]
        or result["starts"][1] == result["starts"][0]
        or result["starts"][1].keys() != result["starts"][0].keys()
        or sorted(a["start"] for a in pooled) != [0, 1]
        or len(selected) != 1
        or selected[0].get("report", {}).get("fit") != fit
    ):
        raise ValueError("Expected the selected fit and two distinct pooled starts")
    for attempt in pooled + selected:
        params = attempt["parameters"]
        checkpoint = attempt.get("report", {}).get("fit")
        if (
            not checkpoint
            or not params
            or params.keys() != spec["formula"]["parameters"].keys()
            or params != checkpoint["parameters"]
            or checkpoint["rk4_substeps"] != attempt["steps"]
            or any(
                checkpoint[k] != fit[k]
                for k in ("graph_sha256", "formula_sha256", "scales")
            )
        ):
            raise ValueError("Incomplete or inconsistent checkpoint")


def _points(train: list[dict], parent: dict) -> list[dict]:
    """Use only the parent's nominations, checked against the observed samples."""
    events = {r["trajectory_id"]: r for r in train}
    points = parent["feedback"]["persistent"]
    if not points or points != parent["decision"]["persistent"]:
        raise ValueError("Missing or inconsistent parent nominations")
    for point in points:
        row = events.get(point["trajectory_id"])
        i = point["index"]
        if (
            row is None
            or type(i) is not int
            or not 0 <= i < len(row["time"])
            or point["target"] != "T"
            or point["time"] != row["time"][i]
            or point["observed"] != row["targets"]["T"][i]
        ):
            raise ValueError("Parent nomination differs from training observation")
    return points


def load(parent_root: Path, revision_root: Path, label: str) -> dict:
    """Read one original, its unchanged restart and its simulated-T filter."""
    if label not in ("cstr-hard-00", "cstr-hard-01"):
        raise ValueError("Expected cstr-hard-00 or cstr-hard-01")
    task, index = "cstr-hard", int(label[-2:])
    plan = sealed_read(parent_root / "plan.json")
    summary = sealed_read(parent_root / "summary.json")
    packet = sealed_read(parent_root / "cstr-hard-input.json")
    original = sealed_read(parent_root / f"{label}.json")
    if set(packet) - {"artifact_sha256", "metadata", "contract", "train", "candidates"}:
        raise ValueError("Unexpected data in training packet")
    if index >= len(packet["candidates"]):
        raise ValueError("Missing parent candidate")
    contract, train = packet["contract"], packet["train"]
    solver._rows(train, "train")
    spec, parent = packet["candidates"][index], original["result"]
    row = _row(summary, label)
    if (
        plan["protocol"] != fitting.PROTOCOL
        or task not in plan["tasks"]
        or packet["artifact_sha256"] != plan["intake"][task]
        or contract["targets"] != ["T"]
        or summary["training_only"] is not True
        or summary["plan"] != plan["artifact_sha256"]
        or original["upstream"] != content_hash([summary["plan"], task, index, spec])
        or row["candidate_sha256"] != content_hash(spec)
        or row["selected"] != parent["selected"]
        or row["decision"] != parent["decision"]["action"]
        or row["decision"] != "review_equations"
    ):
        raise ValueError("Mismatched parent training receipt")
    _check_fit(packet, spec, parent, plan["settings"])
    points = _points(train, parent)

    revision = sealed_read(revision_root / "plan.json")
    frozen = sealed_read(revision_root / "menu.json")
    menu = sealed_read(revision_root / "menu" / f"{label}.json")
    trials = sealed_read(revision_root / "summary.json")
    if (
        revision["protocol"] != "candidate-revisions-1"
        or revision["training_only"] is not True
        or revision["upstream"] != plan["artifact_sha256"]
        or revision["parents"][label] != original["artifact_sha256"]
        or revision["settings"] != plan["settings"]
        or frozen["plan"] != revision["artifact_sha256"]
        or menu["upstream"] != frozen["plan"]
        or frozen["records"][label] != content_hash(menu["result"])
        or trials["menu"] != frozen["artifact_sha256"]
    ):
        raise ValueError("Mismatched revision plan or menu")

    # Reconstruct the edits without fitting. This also verifies unchanged
    # parent coefficients, the added equation and its zero-gain initialization.
    if propose(contract, spec, train, parent) != menu["result"]:
        raise ValueError("Frozen proposals differ from the original training edits")
    data = {
        "contract": contract,
        "train": train,
        "parent_spec": spec,
        "parent": parent,
        "points": points,
    }
    sources = [plan, summary, packet, original, revision, frozen, menu, trials]
    for arm, name in (("control", "refit"), ("child", "filter-00")):
        (proposal,) = [
            p["spec"] for p in menu["result"]["proposals"] if p["name"] == name
        ]
        key = f"{label}-{name}"
        record = sealed_read(revision_root / "fits" / f"{key}.json")
        result = record["result"]
        row = _row(trials, key)
        if (
            record["upstream"] != content_hash([trials["menu"], key, proposal])
            or row["candidate_sha256"] != content_hash(proposal)
            or row["result_sha256"] != content_hash(result)
            or row["action"] != result["decision"]["action"]
            or row["nmse"] != result["nmse"]
        ):
            raise ValueError(f"Mismatched {arm} receipt")
        _check_fit(packet, proposal, result, plan["settings"])
        if result["fit"]["scales"] != parent["fit"]["scales"]:
            raise ValueError("Different observation scales")
        data[f"{arm}_spec"], data[arm] = proposal, result
        sources.append(record)
    edit = data["child_spec"]["revision"]
    if edit["driver"] != "T" or edit["target"] != "T" or edit["form"] != "filtered":
        raise ValueError("Expected a memory of simulated temperature")
    embedding = dict(data["child_spec"]["formula"]["parameters"])
    rate, gain = edit["free"]
    params = parent["fit"]["parameters"]
    if data["control_spec"] != spec | {
        "formula": spec["formula"] | {"parameters": params}
    } or embedding != params | {rate: embedding[rate], gain: 0.0}:
        raise ValueError("Both arms must start at the original selected parent")
    data["embedding"] = embedding
    data["identity"] = content_hash([label, *[a["artifact_sha256"] for a in sources]])
    return data
