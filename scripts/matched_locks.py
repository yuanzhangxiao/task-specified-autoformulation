"""Read the protected training choices and their shared fitting cost.

Each label owns one complement. Only that complement can be decoded, even
when reproducing a warning, and there is no fallback to a different choice.
"""

from __future__ import annotations

import json
import mmap
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import load_feedback_fit as receipts
from scripts import refit_feedback

study = receipts.study


def _inventory(plan: dict, lock: dict) -> dict:
    labels = sorted(lock["choices"])
    splits, events = {}, {}
    for label in labels:
        name, fold = label.split("/")
        case = plan["construction"]["cases"][name]
        splits[label] = case["splits"][fold]
        events[label] = sorted(set(case["data"]["events"]) - set(splits[label]))
    return lock | {"labels": labels, "splits": splits, "events": events}


def index(root: Path) -> dict:
    """Return plan and lock digests, labels, training IDs and choice digests."""
    return _inventory(*receipts._index(root))


def _subset(path: Path, events: list[str]) -> list[dict]:
    """Decode only selected objects from the canonical indented train release.

    The original file has a trailing trajectory_id in each row. Locate those
    delimiters without parsing excluded rows. The caller verifies the selected
    content against the sealed fold hash rather than hashing omitted readings.
    """
    rows = []
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as raw,
    ):
        if raw.find(b'\n    "name": "train",\n    "rows": [\n') < 0:
            raise ValueError("Expected canonical public training rows")
        for event in events:
            end = (
                b'\n        "trajectory_id": '
                + json.dumps(event).encode()
                + b"\n      }"
            )
            at = raw.find(end)
            start = raw.rfind(b"\n      {\n", 0, at)
            if at < 0 or start < 0 or raw.find(end, at + 1) >= 0:
                raise ValueError("Missing or duplicate training row")
            row = json.loads(raw[start : at + len(end)])
            if row["trajectory_id"] != event:
                raise ValueError("Changed training identity")
            row["inputs"] = row.pop("external_inputs")
            row["covariates"] = row.pop("fixed_covariates")
            rows.append(row)
    study.engine.solver._rows(rows, "train")
    return rows


def _input(name: str, data: dict, screen: dict) -> tuple[dict, list]:
    """Verify the prompt, exact fitting complement, and opportunity audit."""
    intake = study.engine.intake
    release = intake.TASKS.get(name, name)
    directory = intake.public.PUBLIC / release
    prompt, source = directory / "proposer_prompt.txt", directory / "train.json"
    if (
        release != data["release"]
        or not release.startswith("phase_c_")
        or not release.isidentifier()
        or any(p.is_symlink() for p in (directory, prompt, source))
    ):
        raise ValueError("Unexpected public training release")
    text = prompt.read_text()
    train = _subset(source, data["events"])
    if (
        content_hash(text) != data["prompt_sha256"]
        or content_hash(train) != data["fold_sha256"]
    ):
        raise ValueError("Changed prompt or training complement")
    contract = study.engine.prose_reader.incumbent(text, train)[1]
    if study.audit_joint_coverage.opportunities(contract, train) != screen:
        raise ValueError("Changed schedule evidence")
    return contract, train


def _work(decision: dict, choice: dict) -> dict:
    """Count original search calls once, including declined retries and probes."""
    branches = decision.get("branches", [])
    rows = [r for b in branches for r in (b["parent"], *b["trials"])]
    probes = sum(b["probe_calls"] for b in branches)
    joint = {
        key: sum(r[key] for r in rows)
        for key in ("search_calls", "retry_calls", "sensitivity_calls")
    }
    joint["probe_calls"] = probes
    joint["search_calls"] += probes
    if decision and (len(rows) != decision["fits"] or joint != decision["work"]):
        raise ValueError("Inconsistent joint search ledger")
    restricted = sum(
        start["shot"]["calls"]
        for trial in choice.get("trials", {}).values()
        for arm in trial.get("arms", [])
        for start in arm.get("starts", [])
    )
    audit = choice.get("confirmation", {})
    stages = audit.get("stages", [])
    protected = sum(s["calls"] for s in stages)
    if protected != audit.get("search_calls", 0) or any(
        s["calls"] != sum(a["calls"] for a in s["attempts"]) for s in stages
    ):
        raise ValueError("Inconsistent protected search ledger")
    work = {
        "search_calls": joint["search_calls"] + restricted + protected,
        "joint_calls": joint["search_calls"],
        "probe_calls": probes,
        "retry_calls": joint["retry_calls"],
        "restricted_calls": restricted,
        "protected_calls": protected,
        "protected_retry_calls": sum(s["calls"] for s in stages[1:]),
        "sensitivity_calls": joint["sensitivity_calls"]
        + (audit.get("information") or {}).get("calls", 0),
    }
    if any(type(v) is not int or v < 0 for v in work.values()):
        raise ValueError("Invalid search counts")
    return work


def _ordinary(folder: Path, decision: dict, packet: dict) -> dict:
    """Reproduce the selected ordinary or warning fit on its original grid."""
    model = packet["model"]
    (entry,) = (
        r
        for b in decision["branches"]
        for r in (b["parent"], *b["trials"])
        if r["id"] == model["id"]
    )
    saved = study._parent(folder, entry, model["spec"])
    if (
        saved["fit"] != model["fit"]
        or saved["numerical_agreement"] is not True
        or saved["input_sha256"]
        != content_hash(
            [
                {"required_inputs": [], **packet["contract"]},
                model["spec"],
                packet["train"],
            ]
        )
        or study.forecast_acceptance.choose(folder, decision, packet["train"])["model"]
        != model
    ):
        raise ValueError("Wrong ordinary training winner")
    packet.update(
        fit=model["fit"], spec=model["spec"], seed=saved["seed"], curves=saved["curves"]
    )
    engine = refit_feedback.engine_for(packet)
    replay = engine.replay({"parameters": saved["fit"]["parameters"]})
    if (
        not replay
        or replay[0] != saved["fit"]
        or any(replay[1][k] != saved[k] for k in ("curves", "nmse", "per_target"))
    ):
        raise ValueError("Ordinary training replay changed")
    report = receipts.release.fit._describe(engine, *replay)
    report["response_shape"] = receipts.release.response_shape.assess(
        report, saved["curves"]
    )
    return packet | {"report": report, "decision": saved["decision"]}


def load(root: Path, label: str) -> dict:
    """Authenticate a single choice, surfacing broken evidence as an exception."""
    plan, lock = receipts._index(root)
    inventory = _inventory(plan, lock)
    if label not in lock["choices"]:
        raise ValueError("Unknown rehearsal label")
    name, _ = label.split("/")
    case = plan["construction"]["cases"][name]
    directory = root / label
    choice = sealed_read(directory / "choice.json")
    coverage = sealed_read(directory / "coverage.json")
    data, model = coverage["input"], choice["model"]
    if (
        choice["artifact_sha256"] != lock["choices"][label]
        or choice["plan"] != lock["plan"]
        or coverage["plan"] != lock["plan"]
        or choice["coverage"] != coverage["artifact_sha256"]
        or data["release"] != case["data"]["release"]
        or data["prompt_sha256"] != case["data"]["prompt_sha256"]
        or data["omitted"] != inventory["splits"][label]
        or data["events"] != inventory["events"][label]
        or choice["omitted"] != data["omitted"]
        or (model is None) != (choice["route"] == "abstain")
    ):
        raise ValueError("Unbound choice or training complement")
    decision = {}
    if choice["joint"] is not None:
        folder, decision, pin = receipts._source(
            root, None, label, plan, choice, coverage
        )
    elif (
        model
        or choice["reason"] != "missing schedule evidence"
        or not coverage["screen"]["blockers"]
    ):
        raise ValueError("Unverified abstention")
    packet = {
        "label": label,
        "choice_sha256": choice["artifact_sha256"],
        "route": choice["route"],
        "events": data["events"],
        "omitted": data["omitted"],
        "work": _work(decision, choice),
        "status": "abstain" if model is None else "ready",
        "reason": choice.get("reason"),
        "action": None,
        "numerical_agreement": None,
    }
    if model is None:
        packet = receipts._withheld(packet, choice) | {"status": "abstain"}
        if not decision:
            packet.update(
                action="insufficient_excitation",
                blockers=coverage["screen"]["blockers"],
            )
        packet["decision"] = {"action": "abstain", "reason": packet["reason"]}
        return packet | {"packet_sha256": content_hash(packet)}

    contract, train = _input(name, data, coverage["screen"])
    if (
        model["contract"] != contract
        or model["guarded"] is not True
        or model["status"] != "selected"
        or choice["route"] not in ("warning", "original")
        or model["artifact_sha256"]
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Unverified training export")
    packet.update(contract=contract, train=train, model=model, numerical_agreement=True)
    if choice.get("recovered"):
        audit = choice["confirmation"]
        if (
            audit["status"] != "protected_agreement"
            or audit["reasons"]
            or audit["domain"]
            or audit["row"]["numerical_agreement"] is not True
            or audit["action"] != audit["row"]["action"]
        ):
            raise ValueError("Unconfirmed protected choice")
        refs = receipts._references(folder, decision, pin, choice, train)
        packet.update(
            receipts._replay(directory / "protected", pin, model, audit, train, *refs)
        )
        packet["decision"] = {
            "action": audit["action"],
            "reasons": audit["row"]["reasons"],
            "persistent": audit["persistent"],
        }
    else:
        packet = _ordinary(folder, decision, packet)
    packet.update(
        action=packet["decision"]["action"], diagnosis=packet["decision"]["reasons"]
    )
    return packet | {"packet_sha256": content_hash(packet)}
