"""Check support, run or reuse joint construction, then test one response revision.

The output of this stage contains decisions only. No omitted-event scores
or manually supplied target/time choices enter it.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import fit_protection
from autoformalism.staged_topology import content_hash
from scripts import (
    audit_joint_coverage,
    audit_joint_domain,
    audit_training_actions,
    forecast_acceptance,
    forecast_domain,
    protected_response,
    response_trials,
)
from scripts import (
    run_joint_rehearsal as base,
)
from scripts import (
    score_joint_rehearsal as original,
)

ROOT = Path("output/response-rehearsal-20261217")
engine = base.engine
POLICY = {
    "protocol": "joint-response-1",
    "training_only": True,
    "screen": "required schedule opportunities before construction",
    "response": response_trials.POLICY,
    "full_refits_per_fold": 1,
    "confirmation": "protect both parent and recovered response",
    "warnings": "only a repeated signed feature error",
    "forecast": "absolute mean NMSE, all events and full fit",
    "limit": base.POLICY["forecast"]["mean_nmse_at_most"],
}


def plan(
    tasks: tuple[str, ...], reuse: Path | None, *, protected: bool = False
) -> dict:
    joint = base.plan(tasks, guarded=protected)
    source = None
    if reuse is not None:
        saved = sealed_read(reuse / "plan.json")
        completed = sealed_read(reuse / "completed.json")
        if (
            content_hash(joint) != saved["artifact_sha256"]
            or completed["plan"] != saved["artifact_sha256"]
        ):
            raise ValueError("Wrong input, code or policy for parent reuse")
        source = completed["artifact_sha256"]
    code = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                audit_joint_coverage,
                audit_joint_domain,
                forecast_acceptance,
                forecast_domain,
                response_trials,
                response_trials.control,
                original,
                original.explain_integrated_decision,
                original.audit_integrated_contrasts,
            )
        ),
    ]
    policy = POLICY
    if protected:
        code.extend(
            Path(m.__file__)
            for m in (
                protected_response,
                protected_response.release,
                audit_training_actions,
            )
        )
        policy = POLICY | {
            "protocol": "joint-protected-response-1",
            "protected": True,
            "recovery": protected_response.POLICY,
        }
    return {
        "policy": policy,
        "construction": joint,
        "reuse": source,
        "code": {p.name: content_hash(p.read_text()) for p in code},
    }


def _parent(path: Path, row: dict, spec: dict) -> dict:
    label = row["id"]
    first = sealed_read(path / "fits" / f"{label}.json")["result"]
    retry = sealed_read(path / "recovery" / f"{label}.json")["result"]
    if (
        row["spec_sha256"] != content_hash(spec)
        or row["original_sha256"] != content_hash(first)
        or retry["parent_sha256"] != row["original_sha256"]
        or row["recovery_sha256"] != content_hash(retry)
    ):
        raise ValueError("Parent receipt identity changed")
    return retry["result"] if retry["status"] == "recovered" else first


def _nominate(results: dict) -> tuple | None:
    winners = []
    for label, record in results.items():
        for arm in record.get("arms", []):
            if not arm.get("passed"):
                continue
            start = arm["starts"][arm["best"]]
            rank = (
                start["trace"]["relative_rmse"],
                start["nmse"],
                len(start["shot"]["parameters"]),
                arm["name"],
                label,
            )
            winners.append((rank, label, arm, start))
    return min(winners, key=lambda r: r[0], default=None)


def _confirm(
    root: Path, pin: str, packet: dict, chosen: tuple, source: tuple, pair: dict
) -> tuple:
    """Release all supported coefficients and run the normal admission checks."""
    _, label, arm, start = chosen
    c, train = packet["contract"], packet["train"]
    original_spec, parent = source
    spec = arm["spec"] | {
        "formula": arm["spec"]["formula"] | {"parameters": start["shot"]["parameters"]}
    }
    result, row = engine._fit(
        root,
        "response",
        pin,
        packet,
        spec,
        engine._policy(base.POLICY["parents"], base.POLICY["calls"]),
    )
    checks = list(row["admission"])
    warning = forecast_acceptance._eligible(row)
    if warning:
        checks = forecast_acceptance.check(packet["responses"], spec, train, result)
    audit = {"parent": label, "form": arm["name"], "row": row, "spec": spec}
    fit = result["fit"]
    if fit:
        audit["trace"] = response_trials._trace(result["curves"], pair)
        audit["domain"] = forecast_domain.check(c, spec, fit, train)
        if audit["domain"]:
            checks.append("between-sample domain")
        for steps in sorted(
            {
                fit["rk4_substeps"],
                max(8, fit["rk4_substeps"], parent["fit"]["rk4_substeps"]),
            }
        ):
            _, before = engine.edits.score._matched(
                packet, original_spec, parent["fit"], steps
            )
            _, new = engine.edits.score._matched(packet, spec, fit, steps)
            restricted = fit | {"parameters": start["shot"]["parameters"]}
            restricted["effective_sources"] = engine.solver._effective_sources(
                spec["graph"], spec["formula"], restricted["parameters"]
            )
            _, protected = engine.edits.score._matched(packet, spec, restricted, steps)
            if not before or not new or not protected:
                checks.append("unverified common replay")
                continue
            checks.extend(fit_protection.violations(before, new))
            checks.extend(fit_protection.violations(protected, new))
            checks.extend(new["reasons"])
            if new["contrasts"]["failures"] or new["contrasts"]["unresolved"]:
                checks.append("unresolved intervention")
    else:
        checks.append("no fitted child")
    audit["reasons"] = sorted(set(checks))
    if checks:
        return audit, None
    signals = [engine.integrated_forecast.inputs(r) for r in train]
    model = {
        "status": "selected",
        "id": row["id"],
        "spec": spec,
        "fit": fit,
        "contract": c,
        "pin": pin,
        "layout": {k: sorted(v) for k, v in signals[0].items() if k != "time"},
    }
    model["artifact_sha256"] = content_hash(model)
    if engine.integrated_forecast.predict(model, signals) != [
        r["predicted"] for r in result["curves"]
    ]:
        raise ValueError("Revised model replay changed")
    return audit, {
        "route": "warning" if warning else "original",
        "model": model,
        "warnings": result["decision"].get("persistent", []),
    }


def _decision(root, folder, decision, train, screen, pin, *, protected=False):
    result = forecast_acceptance.choose(folder, decision, train)
    model = result["model"]
    if model:
        gaps = forecast_domain.check(
            model["contract"], model["spec"], model["fit"], train
        )
        if gaps:
            return {
                "model": None,
                "route": "abstain",
                "reason": "sampled domain",
                "violations": gaps,
            }
        return result
    if decision["reason"] != "no_eligible_fit":
        return result
    intake = sealed_read(folder / "intake.json")
    roster = sealed_read(folder / "roster.json")
    if (
        intake["artifact_sha256"] != decision["intake"]
        or roster["upstream"] != decision["intake"]
    ):
        raise ValueError("Changed intake")
    c = intake["contract"]
    packet = {
        "contract": c,
        "train": train,
        "responses": engine.joint_construction.requests(c, train, intake["screen"]),
    }
    audits, originals = {}, {}
    for branch, spec in zip(
        decision["branches"], roster["result"]["candidates"], strict=True
    ):
        entry = branch["parent"]
        label = entry["id"]
        parent = _parent(folder, entry, spec)
        originals[label] = (spec, parent)
        key = content_hash([pin, entry, screen])
        audits[label] = engine.storage.checkpoint(
            root / "trials",
            label,
            key,
            partial(
                response_trials.investigate,
                root / "restricted" / label,
                packet,
                spec,
                parent,
                key,
            ),
        )
    result["trials"] = audits
    chosen = _nominate(audits)
    if chosen:
        lock = content_hash([pin, audits])
        label = chosen[1]
        confirm = protected_response.confirm if protected else _confirm
        audit, choice = confirm(
            root, lock, packet, chosen, originals[label], audits[label]["pair"]
        )
        result["confirmation"] = audit
        if choice:
            result.pop("reason", None)
            result.update(choice)
    return result


def _one(job):
    root, source, name, fold, omitted, pin, expected, implementation, protected = job
    label = f"{name}/{fold}"
    out = root / label
    text, train, data = engine._input(name, omitted)
    read = engine.prose_reader.incumbent(text, train)
    screen = audit_joint_coverage.opportunities(read[1], train) if read else None
    record = sealed_write(
        out / "coverage.json", {"plan": pin, "input": data, "screen": screen}
    )
    if (
        screen
        and screen["blockers"]
        and engine.integrated_specification.assess(read[1], train)["status"]
        != "conflict"
    ):
        choice = {
            "route": "abstain",
            "reason": "missing schedule evidence",
            "model": None,
        }
        ref = None
    else:
        if source is None:
            folder = out / "joint"
            expected = engine.run(
                folder,
                name,
                limit=base.POLICY["parents"],
                calls=base.POLICY["calls"],
                omit=tuple(omitted),
                joint=True,
                guarded=protected,
            )["artifact_sha256"]
        else:
            folder = source / label
        decision, _ = original._verify_fold(
            folder, expected, implementation, data, omitted, guarded=protected
        )
        if protected:
            audit_training_actions._check_receipts(folder, decision)
            if decision.get("input_opportunities", screen) != screen:
                raise ValueError("Changed training schedule evidence")
        ref = decision["artifact_sha256"]
        choice = engine.storage.checkpoint(
            out,
            "selection",
            content_hash([ref, record]),
            partial(
                _decision,
                out,
                folder,
                decision,
                train,
                screen,
                content_hash([ref, record]),
                protected=protected,
            ),
        )
    final = sealed_write(
        out / "choice.json",
        {
            "coverage": record["artifact_sha256"],
            "joint": ref,
            "plan": pin,
            "omitted": omitted,
            **choice,
        },
    )
    print(label, choice["route"], choice.get("reason"), flush=True)
    return label, final["artifact_sha256"]


def run(
    root: Path,
    workers: int = 1,
    tasks: tuple = base.TASKS,
    reuse: Path | None = None,
    *,
    protected: bool = False,
) -> dict:
    if reuse and (
        root.resolve() == reuse.resolve() or reuse.resolve() in root.resolve().parents
    ):
        raise ValueError("Keep the parent rehearsal immutable")
    with _lock(root):
        saved = sealed_write(
            root / "plan.json", plan(tasks, reuse, protected=protected)
        )
        expected = {}
        if reuse:
            previous = sealed_read(reuse / "completed.json")
            if previous["artifact_sha256"] != saved["reuse"]:
                raise ValueError("Changed rehearsal")
            expected = previous["decisions"]
        joint = saved["construction"]
        pin = saved["artifact_sha256"]
        jobs = [
            (
                root,
                reuse,
                n,
                f,
                o,
                pin,
                expected[f"{n}/{f}"] if reuse else None,
                joint["implementation"],
                protected,
            )
            for n, case in joint["cases"].items()
            for f, o in case["splits"].items()
        ]
        if workers == 1:
            choices = dict(map(_one, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                choices = dict(pool.map(_one, jobs))
        if content_hash(plan(tasks, reuse, protected=protected)) != pin:
            raise ValueError("Input or code changed during run")
        return sealed_write(root / "locked.json", {"plan": pin, "choices": choices})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument(
        "--protected",
        action="store_true",
        help="Use guarded parents and protected all-parameter recovery",
    )
    cli.add_argument("--reuse", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = cli.parse_args()
    if args.protected and not args.root:
        cli.error("--protected requires a separate --root")
    print(
        run(
            args.root or ROOT, args.workers, reuse=args.reuse, protected=args.protected
        )["artifact_sha256"]
    )
