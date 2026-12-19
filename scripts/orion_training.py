"""Guarded joint fitting from public prose and a training complement only."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import audit_training_actions
from scripts import run_integrated_training as joint

Constructor = Callable[[dict, list[dict], int], dict]


def public_rows(prompt: str, train: list[dict]) -> list[dict]:
    """Validate a single training complement without consulting a release."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected public prose")
    if (
        not isinstance(train, list)
        or len(train) < 2
        or not all(isinstance(r, dict) for r in train)
    ):
        raise ValueError("Require at least two training events")
    joint.solver._rows(train, "train")
    return sorted(deepcopy(train), key=lambda row: row["trajectory_id"])


def _identity(constructor_id: str | None) -> dict:
    return joint._identity() | {
        "training": content_hash(Path(__file__).read_text()),
        "constructor": constructor_id,
    }


def _custom_roster(
    folder: Path,
    manifest: dict,
    prompt: str,
    train: list[dict],
    constructor: Constructor,
) -> None:
    """Populate the joint engine's roster checkpoint only after its intake gates."""
    read = joint.prose_reader.incumbent(prompt, train)
    if read is None:
        return
    reader, contract = read
    screen = joint.integrated_specification.assess(contract, train)
    if (
        screen["status"] == "conflict"
        or any(
            contract.get("target_domains", {}).get(t) not in ("positive", "nonnegative")
            for t in contract["targets"]
        )
        or screen["initialization"] not in joint.specification_revision.SHARED
        or joint.fit_contrasts.opportunities(contract, train)["blockers"]
    ):
        return
    intake = sealed_write(
        folder / "intake.json",
        {
            "plan": manifest["artifact_sha256"],
            "reader": reader,
            "contract": contract,
            "screen": screen,
        },
    )
    limit = manifest["policy"]["max_parents"]
    responses = joint.joint_construction.requests(contract, train, screen)

    def make() -> dict:
        request, rows = deepcopy((responses, train))
        roster = constructor(request, rows, limit)
        if request != responses or rows != train:
            raise ValueError("Constructor mutated public inputs")
        if not isinstance(roster, dict) or not all(
            isinstance(roster.get(k), list) for k in ("candidates", "provenance")
        ):
            raise ValueError("Invalid constructor roster")
        specs = roster["candidates"]
        if len(specs) > limit or len(specs) != len(roster["provenance"]):
            raise ValueError("Invalid constructor counts")
        for spec, meta in zip(specs, roster["provenance"], strict=True):
            if not isinstance(spec, dict) or spec.keys() & {
                "fit",
                "parameters",
                "curves",
                "prediction",
                "model",
                "warm_start",
            }:
                raise ValueError("Only unfitted specifications are accepted")
            if meta.get("spec_sha256") != content_hash(spec):
                raise ValueError("Unbound constructor specification")
            joint.solver.validate_formula(spec["graph"], spec["formula"])
            if joint.integrated_roster.forbidden_uses(contract, spec):
                raise ValueError("Forbidden input in constructor specification")
        return roster

    joint.storage.checkpoint(folder, "roster", intake["artifact_sha256"], make)


def _ledger(decision: dict, policy: dict) -> tuple[int, dict]:
    branches = decision.get("branches", [])
    rows = [r for b in branches for r in (b["parent"], *b["trials"])]
    work = {
        key: sum(r[key] for r in rows)
        for key in ("search_calls", "retry_calls", "sensitivity_calls")
    }
    cap = 2 * policy["max_probe_arms"] * policy["probe_calls_per_start"]
    if any(not 0 <= b["probe_calls"] <= cap for b in branches):
        raise ValueError("Response probe budget exceeded")
    work["probe_calls"] = sum(b["probe_calls"] for b in branches)
    work["search_calls"] += work["probe_calls"]
    return len(rows), work


def prepare(
    root: Path,
    prompt: str,
    train: list[dict],
    *,
    parents: int = 2,
    calls: int = 1500,
    constructor: Constructor | None = None,
    constructor_id: str | None = None,
) -> dict:
    """Checkpoint the guarded engine in root/joint, preserving its decision receipts."""
    if constructor is None:
        if constructor_id is not None:
            raise ValueError("Unexpected constructor identity")
    elif (
        not callable(constructor)
        or not isinstance(constructor_id, str)
        or not constructor_id.strip()
    ):
        raise ValueError("A custom constructor needs a stable constructor_id")
    policy = joint._policy(parents, calls, joint=True, guarded=True)
    if "adaptive_fitting" in policy:
        raise ValueError("Unexpected adaptive fitting override")
    rows = public_rows(prompt, train)
    data = {
        "prompt_sha256": content_hash(prompt),
        "fold_sha256": content_hash(rows),
        "events": [row["trajectory_id"] for row in rows],
    }
    folder = root / "joint"
    with joint._lock(folder):
        code = _identity(constructor_id)
        manifest = sealed_write(
            folder / "plan.json", {"policy": policy, "input": data, "code": code}
        )
        if constructor is not None:
            _custom_roster(folder, manifest, prompt, rows, constructor)
        decision, model = joint._pipeline(folder, manifest, prompt, rows)
        if (
            code != _identity(constructor_id)
            or content_hash(rows) != data["fold_sha256"]
        ):
            raise ValueError("Source or input changed while training")
        if model:
            saved = sealed_write(
                folder / "model.json",
                {k: v for k, v in model.items() if k != "artifact_sha256"},
            )
            if saved != model:
                raise ValueError("Inconsistent export")
        elif (folder / "model.json").exists():
            raise ValueError("Unexpected model after abstention")
        count, work = _ledger(decision, policy)
        result = decision | {
            "plan": manifest["artifact_sha256"],
            "fits": count,
            "work": work,
            "disposition": joint.training_actions.decide(decision),
            "training_only": True,
            "specification_changed": False,
        }
        audit_training_actions._check_receipts(folder, result)
        return sealed_write(folder / "decision.json", result)
