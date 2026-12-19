"""Choose a protected recovery from already guarded *training* receipts."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import (
    conditional_coefficients,
    matched_locks,
    orion_training,
    recovery_branches,
    recovery_envelope,
    recovery_feedback,
    recovery_pulse,
    recovery_search,
    run_pulse_revision_panel,
    run_recovery_panel,
)


def _menu(
    folder: Path, decision: dict, contract: dict, train: list[dict]
) -> tuple | None:
    """Rank supported rare comparisons by affine block size, then parent ID."""
    roster = sealed_read(folder / "roster.json")
    if roster["upstream"] != decision["intake"]:
        raise ValueError("Roster and public intake differ")
    pool = []
    for branch, spec in zip(
        decision["branches"], roster["result"]["candidates"], strict=True
    ):
        parent = branch["parent"]
        if content_hash(spec) != parent["spec_sha256"]:
            raise ValueError("Parent and training roster differ")
        support = recovery_search.checks.fit.analyze_support(contract, spec, train)
        if (
            support["missing"]
            or support["missing_inputs"]
            or not support["rare_events"]
        ):
            continue
        keys = sorted(spec["formula"]["parameters"].keys() - support["fixed"].keys())
        size = len(conditional_coefficients.choose(spec, keys))
        if size:
            pool.append((-size, parent["id"], spec))
    for _, label, spec in sorted(pool, key=lambda item: item[:2]):
        variants = list(recovery_search.alternatives(contract, train, spec, 100))
        if len(variants) > 1:
            return label, variants
    return None


def _rare(
    root: Path, pin: str, folder: Path, decision: dict, contract: dict, train: list
) -> dict:
    """Compare unchanged and delayed alternatives on the same training rows."""
    menu = _menu(folder, decision, contract, train)
    if not menu:
        return {}
    parent, variants = menu
    arms = {}
    for name, spec in variants:
        key = content_hash([pin, parent, name, spec, train])
        path = root / name
        run = partial(
            recovery_branches.run, path, key, contract, train, name, spec, True
        )
        arms[name] = orion_training.joint.storage.checkpoint(path, "decision", key, run)
    return arms


def _pulse(root: Path, pin: str, model: dict, train: list) -> tuple[dict, dict]:
    """Allow nested pulse edits only for an independently replayed new forecast."""
    contract = model["contract"]
    e = recovery_search.checks._engine(contract, model["spec"], train, 100, 8)
    point = model["fit"]["parameters"]
    parent = recovery_search.replay(e, point)
    if parent["failures"] or parent["report"]["fit"] != model["fit"]:
        raise ValueError("Recovery parent failed independent replay")
    ref = parent["report"]
    arms = {}
    for j, group in enumerate(recovery_pulse.groups(e, ref)):
        for degree in (1, 2):
            name = f"pulse-{j}-degree-{degree}"
            spec = recovery_pulse.extend(
                e.spec, point, group | {"stress": "domain"}, degree
            )
            key = content_hash([pin, model["artifact_sha256"], spec, train])
            path = root / name
            run = partial(
                run_pulse_revision_panel._fit,
                path,
                key,
                contract,
                train,
                ref,
                name,
                spec,
            )
            arms[name] = orion_training.joint.storage.checkpoint(
                path, "decision", key, run
            )
    return arms, ref


def _scalar(
    root: Path, pin: str, folder: Path, decision: dict, model: dict, train: list
) -> tuple[dict, dict]:
    """Preserve the old scalar fit unless both mean and worst event improve."""
    packet = matched_locks._ordinary(
        folder,
        decision,
        {
            "label": "scalar",
            "model": model,
            "train": train,
            "contract": model["contract"],
            "route": "warning",
        },
    )
    packet["packet_sha256"] = content_hash(packet)
    arms = recovery_envelope.recover(root, packet, pin, control_only=True)
    arms.update(recovery_feedback.recover(root, packet, pin))
    return arms, packet["report"]


def _compare(
    root: Path, stage: str, arms: dict, ref: dict | None
) -> tuple[dict, dict | None]:
    """Publish every challenger, including the ones rejected before optimization."""
    selected = run_recovery_panel.choose(arms, ref)
    options = {}
    for label, result in arms.items():
        path = root / stage / label / "decision.json"
        if sealed_read(path)["result"] != result:
            raise ValueError("Challenger receipt differs")
        options[label] = {
            "result_sha256": content_hash(result),
            **{k: result.get(k) for k in ("nmse", "worst", "route", "reasons")},
        }
    return {
        "stage": stage,
        "selected": selected,
        "options": options,
        "reference": {"nmse": ref["nmse"], "worst": recovery_envelope.worst(ref)}
        if ref
        else None,
    }, arms[selected] if selected else None


def recover(
    root: Path, key: str, folder: Path, decision: dict, baseline: dict, train: list
) -> tuple[list, dict | None]:
    """Never reopen a protected success, an unsupported intake or a domain refusal."""
    pin = content_hash([key, decision["artifact_sha256"], baseline["artifact_sha256"]])
    if baseline["route"] == "warning" and not baseline.get("recovered"):
        model = baseline["model"]
        if len(model["contract"]["targets"]) == 1:
            arms, ref = _scalar(root, pin, folder, decision, model, train)
            audit, winner = _compare(root, "scalar", arms, ref)
            return [audit], winner
    if not (
        baseline["route"] == "abstain"
        and baseline["reason"] == decision.get("reason") == "no_eligible_fit"
        and not decision["input_opportunities"]["blockers"]
    ):
        return [], None

    intake = sealed_read(folder / "intake.json")
    if intake["artifact_sha256"] != decision["intake"]:
        raise ValueError("Changed public interpretation")
    arms = _rare(root / "rare", pin, folder, decision, intake["contract"], train)
    audit, winner = _compare(root, "rare", arms, None)
    if winner is None or winner["route"] != "warning":
        return [audit], winner
    arms, ref = _pulse(root / "pulse", pin, winner["model"], train)
    pulse, revised = _compare(root, "pulse", arms, ref)
    return [audit, pulse], revised or winner


def work(root: Path, audits: list[dict]) -> dict:
    """Keep unlike units separate. Timers include unsuccessful optimizer work."""
    count = {
        "arms": 0,
        "scan_points": 0,
        "projection_rollouts": 0,
        "optimizer_calls": 0,
        "sensitivity_calls": 0,
        "unmetered_attempts": 0,
    }
    for audit in audits:
        for name, option in audit["options"].items():
            path = root / audit["stage"] / name
            result = sealed_read(path / "decision.json")["result"]
            if content_hash(result) != option["result_sha256"]:
                raise ValueError("Unbound recovery ledger")
            count["arms"] += 1
            count["sensitivity_calls"] += (result.get("information") or {}).get(
                "calls", 0
            )
            if (path / "start.json").exists():
                for point in sealed_read(path / "start.json")["run"]["history"]:
                    count["scan_points"] += 1
                    count["projection_rollouts"] += point.get("rollouts", 0)
                    count["unmetered_attempts"] += int("rollouts" not in point)
            for pattern in ("terminal-*.json", "margin-*.json"):
                for file in sorted(path.glob(pattern)):
                    shot = sealed_read(file)["result"]
                    count["optimizer_calls"] += shot.get("calls", 0)
                    count["unmetered_attempts"] += int("calls" not in shot)
    return count
