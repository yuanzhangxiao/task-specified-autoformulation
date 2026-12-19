"""Optional public signed-target fitter. Does not replace the protected pipeline."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import integrated_forecast as forecast
from autoformalism.staged_topology import content_hash
from scripts import forecast_acceptance, orion_training
from scripts import orion_signed_engine as engine

joint = orion_training.joint
inputs = forecast.inputs


def implementation() -> dict[str, str]:
    paths = (
        Path(__file__),
        Path(engine.__file__),
        Path(engine.dense.__file__),
        Path(engine.forecast_domain.__file__),
        Path(forecast_acceptance.__file__),
    )
    return {p.name: content_hash(p.read_text()) for p in paths}


def predict(model: dict, events: list[dict]) -> list[dict]:
    """Run a signed export with public signals and time-zero readings only."""
    if (
        not isinstance(model, dict)
        or model.get("status") != "selected"
        or model.get("domain_policy") != engine.POLICY
        or model.get("guarded") is not True
        or model.get("artifact_sha256")
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Expected a sealed signed forecast")
    c, s, f = model["contract"], model["spec"], model["fit"]
    engine.domains(c)
    forecast._verify(c, s, f)
    layout = model["layout"]
    if set(layout) != {"inputs", "auxiliaries", "covariates", "initial"} or set(
        layout["initial"]
    ) != set(c["targets"]):
        raise ValueError("Invalid input layout")
    rows = []
    for i, event in enumerate(events):
        if event.keys() != {"time", *layout} or any(
            set(event[k]) != set(layout[k]) for k in layout
        ):
            raise ValueError("Expected public signals and initial targets only")
        rows.append(
            {
                "trajectory_id": f"train_replay_{i}",
                "targets": {
                    n: [x] * len(event["time"]) for n, x in event["initial"].items()
                },
                **{
                    k: event[k] for k in ("time", "inputs", "auxiliaries", "covariates")
                },
            }
        )
    replay = forecast.gates.replay(s, f, rows, "train", c)
    issues = replay["reasons"] or engine.audit(c, s, f, rows)
    if issues:
        raise ValueError(f"Signed forecast failed replay {issues}")
    return [row["predicted"] for row in replay["curves"]]


def _admit(request: dict, spec: dict, train: list, results: list) -> tuple[list, bool]:
    """Apply ordinary public, contrast and information checks plus the signed audit."""
    c = request["original"]
    r = results[-1]
    decision = r["decision"]
    if not r["numerical_agreement"] or r["fit"] is None:
        return decision["reasons"] or ["unconfirmed terminal"], False
    if r.get("domain_policy") != engine.POLICY:
        raise ValueError("Unsigned receipt")
    warning = (
        decision["action"] == "review_equations"
        and decision["reasons"] == [forecast_acceptance.POLICY["warning"]]
        and bool(decision.get("persistent"))
    )
    issues = engine.audit(c, spec, r["fit"], train)
    if len(results) > 1:
        issues.extend(
            joint.integrated_recovery._preserve(c, spec, train, results[0], r)
        )
    report = joint.integrated_recovery._selected(r)
    if report["response_shape"]["status"] == "mismatch":
        issues.append("unresolved response shape")
    if warning:
        issues.extend(forecast_acceptance.check(request, spec, train, r))
    else:
        issues.extend(forecast.admit(c, train, spec, r))
        if not issues:
            issues.extend(joint.joint_construction.check(request, spec, train, r))
    return sorted(set(issues)), warning


def _roster(request: dict, train: list, limit: int, constructor) -> dict:
    req, rows = deepcopy((request, train))
    batch = constructor(req, rows, limit)
    if req != request or rows != train:
        raise ValueError("Constructor changed fitting data")
    if not isinstance(batch, dict) or not all(
        isinstance(batch.get(k), list) for k in ("candidates", "provenance")
    ):
        raise ValueError("Invalid constructor response")
    if len(batch["candidates"]) > limit or len(batch["candidates"]) != len(
        batch["provenance"]
    ):
        raise ValueError("Invalid candidate count")
    for spec, meta in zip(batch["candidates"], batch["provenance"], strict=True):
        if spec.keys() & {
            "fit",
            "parameters",
            "curves",
            "prediction",
            "model",
            "warm_start",
        } or meta["spec_sha256"] != content_hash(spec):
            raise ValueError("Require unfitted, bound specifications")
        joint.solver.validate_formula(spec["graph"], spec["formula"])
        if joint.integrated_roster.forbidden_uses(request["original"], spec):
            raise ValueError("Forbidden public input")
    return batch


def _select(root: Path, manifest: dict, prompt: str, rows: list, constructor) -> dict:
    policy = manifest["policy"]
    plan = manifest["artifact_sha256"]
    work = {"search_calls": 0, "retry_calls": 0, "sensitivity_calls": 0}
    records = []
    held = {
        "route": "abstain",
        "model": None,
        "stage": "intake",
        "work": work,
        "candidates": records,
    }
    reading = joint.prose_reader.incumbent(prompt, rows)
    if reading is None:
        return held | {"reason": "unsupported_interpretation"}
    reader, c = reading
    try:
        engine.domains(c)
    except ValueError:
        return held | {"reason": "outside_explicit_signed_scope"}
    screen = joint.integrated_specification.assess(c, rows)
    schedule = joint.fit_contrasts.opportunities(c, rows)
    sealed_write(
        root / "intake.json",
        {
            "plan": plan,
            "reader": reader,
            "contract": c,
            "screen": screen,
            "schedule": schedule,
        },
    )
    if screen["status"] == "conflict":
        return held | {"reason": "review_specification_or_data"}
    if screen["initialization"] not in joint.specification_revision.SHARED:
        return held | {"reason": "unsupported_preparation"}
    if schedule["blockers"]:
        return held | {
            "reason": "missing schedule evidence",
            "blockers": schedule["blockers"],
        }
    request = joint.joint_construction.requests(c, rows, screen)
    roster = joint.storage.checkpoint(
        root,
        "roster",
        content_hash([plan, request]),
        lambda: _roster(request, rows, policy["max_parents"], constructor),
    )
    winners = []
    for i, s in enumerate(roster["candidates"]):
        label = f"p{i:02d}"
        key = content_hash([plan, request, roster, label])
        results = engine.attempts(
            root / label,
            key,
            c,
            s,
            rows,
            policy["calls_per_start"],
            manifest["recovery"],
        )
        for j, r in enumerate(results):
            calls = sum(a["calls"] for a in r["attempts"])
            work["search_calls"] += calls
            if j:
                work["retry_calls"] += calls
            work["sensitivity_calls"] += (r.get("information") or {}).get("calls", 0)
        r = results[-1]
        issues, warning = _admit(request, s, rows, results)
        record = {
            "id": label,
            "receipts": [content_hash(item) for item in results],
            "stages": len(results),
            "numerical_agreement": r["numerical_agreement"],
            "decision": r["decision"],
            "reasons": issues,
            "nmse": r["nmse"],
            "information": (r.get("information") or {}).get("status"),
        }
        records.append(record)
        if not issues:
            rank = (warning, r["nmse"], len(r["fit"]["parameters"]), label)
            winners.append((rank, s, r))
    if not winners:
        return held | {
            "stage": "signed",
            "reason": "no_eligible_fit" if records else "no_eligible_graph",
        }
    rank, s, r = min(winners, key=lambda item: item[0])
    warning, _, _, label = rank
    signals = [inputs(row) for row in rows]
    model = {
        "id": label,
        "contract": c,
        "status": "selected",
        "spec": s,
        "fit": r["fit"],
        "plan": plan,
        "guarded": True,
        "domain_policy": engine.POLICY,
        "layout": {k: sorted(v) for k, v in signals[0].items() if k != "time"},
    }
    model["artifact_sha256"] = content_hash(model)
    if predict(model, signals) != [row["predicted"] for row in r["curves"]]:
        raise ValueError("Signed initial-only replay changed")
    return held | {
        "stage": "signed",
        "route": "warning" if warning else "original",
        "reason": forecast_acceptance.POLICY["warning"]
        if warning
        else "passed signed training checks",
        "model": model,
    }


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
    """Fit generated public parents with a guarded feature stage and one finer retry.

    No parent revision or rare-pulse envelope recovery is attempted here.
    The optional constructor is trusted Python, never a generated program.
    """
    if type(recovery) is not bool or joint.adaptive_fitting.enabled():
        raise ValueError("Invalid signed search override")
    if constructor is None:
        if constructor_id is not None:
            raise ValueError("Unexpected constructor identity")
        constructor = joint.joint_construction.generate
    elif (
        not callable(constructor)
        or not isinstance(constructor_id, str)
        or not constructor_id.strip()
    ):
        raise ValueError("Missing signed constructor identity")
    rows = orion_training.public_rows(prompt, train)
    policy = joint._policy(parents, calls, joint=True, guarded=True)
    identity = orion_training._identity(constructor_id)
    with _lock(root):
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": engine.POLICY,
                "public": content_hash([prompt, rows]),
                "implementation": implementation(),
                "code": identity,
                "training_only": True,
                "events": [r["trajectory_id"] for r in rows],
                "recovery": recovery,
                "policy": {
                    k: policy[k]
                    for k in (
                        "max_parents",
                        "seed",
                        "calls_per_start",
                        "retry_calls_per_start",
                    )
                },
            },
        )
        choice = _select(root, plan, prompt, rows, constructor)
        if (
            implementation() != plan["implementation"]
            or identity != orion_training._identity(constructor_id)
            or content_hash([prompt, rows]) != plan["public"]
        ):
            raise ValueError("Changed signed fitting inputs or implementation")
        return sealed_write(
            root / "choice.json",
            choice
            | {
                "plan": plan["artifact_sha256"],
                "training_only": True,
                "joint_disposition": {
                    "stage": choice["stage"],
                    "reason": choice["reason"],
                },
            },
        )
