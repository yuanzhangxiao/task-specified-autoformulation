"""Training-only protected fitting and conditional recovery from public inputs.

The caller supplies an empty or previously bound result directory. Treatments
with no forecast remain explicit. Resolve an integration error by fixing its
cause, never by silently converting the error into an experimental abstention.
"""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import integrated_forecast
from autoformalism.staged_topology import content_hash
from scripts import matched_locks, orion_recovery, orion_training, recovery_archive
from scripts import run_response_rehearsal as protected


def implementation() -> dict[str, str]:
    """Pin the extra fitting code independently of scoring and top-level CLIs."""
    names = (
        *recovery_archive.COMMON,
        "audit_joint_domain",
        "audit_joint_response",
        "audit_training_actions",
        "orion_fitting",
        "orion_training",
        "orion_recovery",
        "recovery_branches",
        "recovery_polish",
        "recovery_response",
        "recovery_pulse",
        "recovery_envelope",
        "recovery_feedback",
        "refit_feedback",
        "response_trials",
        "run_response_rehearsal",
        "run_recovery_panel",
        "run_pulse_revision_panel",
    )
    return {
        k: content_hash(Path(__file__).with_name(k + ".py").read_text()) for k in names
    }


def _verify(choice: dict, folder: Path, train: list[dict]) -> None:
    """Bind the public contract and replay with initial readings only."""
    model = choice["model"]
    if choice["route"] == "abstain":
        if model is not None or not choice.get("reason"):
            raise ValueError("Invalid abstention")
        return
    if (
        choice["route"] not in ("warning", "original")
        or not model
        or model.get("guarded") is not True
        or model["status"] != "selected"
        or model["contract"] != sealed_read(folder / "intake.json")["contract"]
        or model["artifact_sha256"]
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Invalid protected forecast")
    integrated_forecast.predict(
        model, [integrated_forecast.inputs(row) for row in train]
    )
    if protected.forecast_domain.check(
        model["contract"], model["spec"], model["fit"], train
    ):
        raise ValueError("Selected forecast failed its training domain check")


def _baseline(root: Path, decision: dict, train: list, pin: str) -> dict:
    """Run the unchanged guarded decision, retaining all confirmation attempts."""
    folder = root / "joint"
    screen = decision.get("input_opportunities")
    if decision.get("reason") == "insufficient_input_evidence":
        if not screen or not screen["blockers"]:
            raise ValueError("Missing schedule evidence not documented")
        result = {
            "route": "abstain",
            "model": None,
            "reason": "missing schedule evidence",
            "blockers": screen["blockers"],
        }
    else:
        result = protected._decision(
            root, folder, decision, train, screen, pin, protected=True
        )
    _verify(result, folder, train)
    return sealed_write(
        root / "baseline.json",
        result
        | {
            "plan": pin,
            "joint": decision["artifact_sha256"],
            "work": matched_locks._work(decision, result),
        },
    )


def _summary(result: dict) -> dict:
    """Retain warnings even when a new, admissible model replaces the old one."""
    route = result["route"]
    if route == "abstain":
        reason = result["reason"]
    elif route == "warning":
        reason = protected.forecast_acceptance.POLICY["warning"]
    else:
        reason = "passed protected training checks"
    return {"route": route, "model": result["model"], "reason": reason}


def fit_public(
    root: Path,
    prompt: str,
    train: list[dict],
    *,
    parents: int = 2,
    calls: int = 1500,
    recovery: bool = True,
    constructor: orion_training.Constructor | None = None,
    constructor_id: str | None = None,
) -> dict:
    """Select from fresh guarded fits or abstain. Never read named benchmark data.

    The optional constructor must be a deterministic trusted Python adapter for
    unfitted graphs. Bind its implementation and configuration in constructor_id.
    calls caps the primary starts only. Protected confirmation and conditional
    rescue have their own fixed budgets. The caller must retain route and reason.
    """
    if type(recovery) is not bool:
        raise ValueError("Expected a Boolean recovery policy")
    if constructor is not None and (
        not callable(constructor)
        or not isinstance(constructor_id, str)
        or not constructor_id.strip()
    ):
        raise ValueError("A custom constructor needs a stable constructor_id")
    if constructor is None and constructor_id is not None:
        raise ValueError("Unexpected constructor identity")
    if orion_training.joint.adaptive_fitting.enabled():
        raise ValueError("Unexpected adaptive fitting override")
    train = orion_training.public_rows(prompt, train)
    with _lock(root):
        code = implementation()
        policy = orion_training.joint._policy(parents, calls, joint=True, guarded=True)
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "orion-training-1",
                "training_only": True,
                "prompt_sha256": content_hash(prompt),
                "fold_sha256": content_hash(train),
                "events": [r["trajectory_id"] for r in train],
                "policy": policy,
                "protected": protected.protected_response.POLICY,
                "recovery": recovery,
                "implementation": code,
                "joint": orion_training._identity(constructor_id),
            },
        )
        decision = orion_training.prepare(
            root,
            prompt,
            train,
            parents=parents,
            calls=calls,
            constructor=constructor,
            constructor_id=constructor_id,
        )
        pin = plan["artifact_sha256"]
        baseline = _baseline(root, decision, train, pin)
        audits, winner = [], None
        if recovery:
            audits, winner = orion_recovery.recover(
                root / "recovery", pin, root / "joint", decision, baseline, train
            )
        selection = _summary(winner or baseline)
        stage = "confirmation" if baseline.get("recovered") else "joint"
        if winner:
            _verify(winner, root / "joint", train)
            stage = next(a["stage"] for a in reversed(audits) if a["selected"])
        if (
            code != implementation()
            or plan["joint"] != orion_training._identity(constructor_id)
            or plan["fold_sha256"] != content_hash(train)
        ):
            raise ValueError("Training identity changed during selection")
        return sealed_write(
            root / "choice.json",
            selection
            | {
                "plan": pin,
                "stage": stage,
                "training_only": True,
                "baseline": _summary(baseline)
                | {"receipt": baseline["artifact_sha256"]},
                "joint_disposition": decision["disposition"],
                "comparisons": audits,
                "work": baseline["work"]
                | {"recovery": orion_recovery.work(root / "recovery", audits)},
            },
        )
