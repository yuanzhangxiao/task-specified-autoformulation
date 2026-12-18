"""Replay training decisions under their recorded implementation, without scoring."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    audit_joint_coverage,
    omission_bound,
    training_actions,
)
from scripts import (
    score_joint_rehearsal as score,
)

engine = score.engine


def _inventory(source: Path) -> dict[str, str]:
    """Check completeness against the rehearsal manifest when available."""
    found = {
        str(path.parent.relative_to(source)): sealed_read(path)["artifact_sha256"]
        for path in sorted(source.rglob("decision.json"))
    }
    if not found:
        raise ValueError("No training decisions")
    if (source / "completed.json").exists():
        completed = sealed_read(source / "completed.json")
        plan = sealed_read(source / "plan.json")
        expected = {
            f"{k}/{f}" for k, case in plan["cases"].items() for f in case["splits"]
        }
        if (
            completed["plan"] != plan["artifact_sha256"]
            or found.keys() != expected
            or found != completed["decisions"]
        ):
            raise ValueError("Incomplete or changed training decisions")
    return found


def _check_receipts(folder: Path, decision: dict) -> None:
    """A traceable fit hash alone cannot validate copied decision fields."""
    export = (
        sealed_read(folder / "model.json") if decision["status"] == "selected" else None
    )
    seen = False
    for branch in decision.get("branches", []):
        for row in (branch["parent"], *branch["trials"]):
            # _verify_fold has already checked the identifier and both receipt seals.
            name = f"{row['id']}.json"
            initial = sealed_read(folder / "fits" / name)["result"]
            retry = sealed_read(folder / "recovery" / name)["result"]
            chosen = retry["result"] if retry["status"] == "recovered" else initial
            fields = {
                "original_sha256": content_hash(initial),
                "recovery_sha256": content_hash(retry),
                "recovery": retry["status"],
                "retry_reason": retry["reason"],
                "structural_error": chosen["feedback"]["structural_error"],
                "action": chosen["decision"]["action"],
                "reasons": chosen["decision"]["reasons"],
                "nmse": chosen["nmse"],
                "information": (chosen["information"] or {}).get("status"),
                "numerical_agreement": chosen["numerical_agreement"],
            }
            if any(row[k] != v for k, v in fields.items()):
                raise ValueError("Decision evidence differs from chosen fit")
            if export and row["id"] == export["id"]:
                if (
                    content_hash(export["spec"]) != row["spec_sha256"]
                    or export["fit"] != chosen["fit"]
                ):
                    raise ValueError("Export differs from winning fit")
                seen = True
    if export and not seen:
        raise ValueError("Missing winning fit")


def _verify(
    folder: Path, expected: str, identity: dict
) -> tuple[dict, dict, list, dict]:
    plan = sealed_read(folder / "plan.json")
    observed = plan["input"]
    omit = observed["omitted"]
    text, train, data = engine._input(observed["release"], omit)
    # Prior implementations accepted only the original unguarded policy.
    kw = {"guarded": True} if plan["policy"].get("guarded") else {}
    decision, _ = score._verify_fold(folder, expected, identity, data, omit, **kw)
    _check_receipts(folder, decision)
    public = engine.prose_reader.incumbent(text, train)
    if public is None and "intake" not in decision:
        return decision, {}, train, data
    intake = sealed_read(folder / "intake.json")
    if (
        public != (intake["reader"], intake["contract"])
        or intake["artifact_sha256"] != decision["intake"]
        or intake["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError("Changed public interpretation")
    return decision, intake["contract"], train, data


def _replay(
    decision: dict, contract: dict, train: list, data: dict, controls: bool
) -> dict:
    schedule = audit_joint_coverage.opportunities(contract, train) if contract else None
    route = training_actions.decide(decision, schedule=schedule)
    if "disposition" in decision and decision["disposition"] != route:
        raise ValueError("Inconsistent saved disposition")
    result = {
        "decision": decision["artifact_sha256"],
        "release": data["release"],
        "omitted": data["omitted"],
        "event_count": len(train),
        "original_status": decision["status"],
        "search_calls": decision["work"]["search_calls"],
        "schedule": schedule,
        "disposition": route,
    }
    # These are separate hypothetical restrictions on full training sets.
    # They cannot change the decision on any actual candidate.
    if controls and not data["omitted"] and contract:
        result["controls"] = {
            u: omission_bound.assess(contract, train, u)
            for u in sorted(contract["external_inputs"])
        }
    return result


def _summarize(cases: dict) -> dict:
    records = [c["disposition"] for c in cases.values()]
    controls = [b for c in cases.values() for b in c.get("controls", {}).values()]
    return {
        "decisions": dict(Counter(r["status"] for r in records)),
        "candidates": dict(
            Counter(v["status"] for r in records for v in r["candidates"].values())
        ),
        "search_calls_on_blocked_schedules": sum(
            c["search_calls"]
            for c in cases.values()
            if (c["schedule"] or {}).get("blockers")
        ),
        "omission_controls": len(controls),
        "omissions_excluded": sum(b["mean_excluded"] for b in controls),
    }


def run(source: Path, root: Path, *, controls: bool = False) -> dict:
    """Bind each record to the public complement, sealed fits and policy."""
    source, root = source.resolve(), root.resolve()
    if root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Keep replay separate from its source")
    with _lock(root):
        decisions = _inventory(source)
        identity = engine._identity()
        files = [
            Path(__file__),
            *(
                Path(m.__file__)
                for m in (
                    training_actions,
                    omission_bound,
                    audit_joint_coverage,
                    score,
                    score.explain_integrated_decision,
                    score.audit_integrated_contrasts,
                    score.run_joint_rehearsal,
                )
            ),
        ]

        def audit_code():
            return {p.name: content_hash(p.read_text()) for p in files}

        plan = sealed_write(
            root / "plan.json",
            {
                "decisions": decisions,
                "training_only": True,
                "controls": controls,
                "implementation": identity,
                "audit_code": audit_code(),
                "protocol": training_actions.PROTOCOL,
            },
        )
        cases = {}
        for i, (name, expected) in enumerate(decisions.items()):
            # Reverify the training release and receipts on every resume, even if
            # this case already has an immutable diagnostic checkpoint.
            args = _verify(source / name, expected, identity)
            key = content_hash([plan["artifact_sha256"], name, expected])
            cases[name] = engine.storage.checkpoint(
                root / "cases",
                f"{i:04d}",
                key,
                lambda args=args: _replay(*args, controls),
            )
        if (
            _inventory(source) != decisions
            or engine._identity() != identity
            or audit_code() != plan["audit_code"]
        ):
            raise ValueError("Changed replay inputs")
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "counts": _summarize(cases),
                "cases": cases,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Test complete omission of each external input separately",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.source, args.root, controls=args.controls)["counts"], indent=2
        )
    )
