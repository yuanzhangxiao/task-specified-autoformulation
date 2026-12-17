"""Contrast an open pathway requirement with a candidate using that input alone.

Synthetic training exercise. A, B and C are fully supplied input histories here.
Independent interventions on an endogenous state cannot be presumed from its name.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.data import DatasetSplit, SplitName, Trajectory
from autoformalism.expressions import ValidationContext
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import integrated_specification, revision_rehearsal
from autoformalism.search import topology_compatibility as topology
from autoformalism.search.construction_ledger import Draft
from autoformalism.search.topology_repair_generator import generate_repairs


def example(*, covary: bool = False, unequal_start: bool = False) -> tuple[dict, list]:
    """Exact samples of D' = A+B, or D' = A with different initial values."""
    contract = {
        "mode": "system",
        "external_inputs": ["A", "B", "C"],
        "targets": ["D"],
        "required_inputs": ["A"],
        "requirements": [{"id": "r", "text": "A must influence D."}],
        "required_paths": [
            {"requirement_id": "r", "kind": "path", "source": "A", "target": "D"}
        ],
        "initialization_mode": "observed_initial",
    }
    rows = []
    for i in (0, 1):
        pulse = [0, 2 * i, 0, 0]
        # Exact integral of a triangular pulse sampled at all knots.
        effect = [2 * i] * 4 if unequal_start else [0, i, 2 * i, 2 * i]
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": [0, 1, 2, 3],
                "inputs": {
                    "A": [1] * 4,
                    "B": pulse,
                    "C": pulse.copy() if covary else [0] * 4,
                },
                "targets": {"D": [10 + t + v for t, v in enumerate(effect)]},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    return contract, rows


def _candidate(target: str, source: str) -> Draft:
    """One differential equation with precisely one driver."""
    term = {
        "sources": [source],
        "outer_weight_sign": "unrestricted",
        "scientific_role": "response",
    }
    return Draft.model_validate(
        {
            "variables": [
                {
                    "name": target,
                    "definition": "differential",
                    "scientific_role": "output",
                }
            ],
            "equations": [{"name": target, "terms": [term]}],
        }
    )


def _evidence(rows: list[dict]) -> topology.TrainingCompatibilityEvidence:
    """These controls have exact values, fully supplied knots and observed starts."""
    samples = tuple(
        Trajectory(
            trajectory_id=r["trajectory_id"],
            time=np.asarray(r["time"], dtype=float),
            targets={k: np.asarray(v, dtype=float) for k, v in r["targets"].items()},
            external_inputs={
                k: np.asarray(v, dtype=float) for k, v in r["inputs"].items()
            },
            auxiliaries={},
            fixed_covariates={},
            derivatives={},
        )
        for r in rows
    )
    drivers = tuple(rows[0]["inputs"])
    (target,) = rows[0]["targets"]
    return topology.build_evidence(
        DatasetSplit(SplitName.TRAIN, samples, "synthetic"),
        ValidationContext(targets=(target,), external_inputs=drivers),
        topology.EvidenceContract(
            provenance="Exact synthetic controls with piecewise linear inputs",
            dependencies_exhaustive=True,
            shared_parameters=True,
            open_loop=True,
            reset_impulse_free=True,
            uniqueness_assumed=True,
            initial_rules={target: topology.InitialRule(mode="observed_initial")},
            interpolation=dict.fromkeys(drivers, "linear_complete_knots"),
            absolute_error_bounds=dict.fromkeys((*drivers, target), 0),
        ),
    )


def examine(contract: dict, rows: list[dict]) -> dict:
    """Check the open task and the more restrictive equation separately."""
    screen = integrated_specification.assess(contract, rows)
    if screen["status"] == "conflict" or any(
        contract.get(k) for k in ("forbidden_paths", "forbidden_inputs")
    ):
        raise ValueError("Use the open requirement for candidate generation")
    if contract["initialization_mode"] != "observed_initial" or any(
        r["auxiliaries"] or r["covariates"] for r in rows
    ):
        raise ValueError("Expected the observed-initial synthetic example")
    (path,) = contract["required_paths"]
    y, source = path["target"], path["source"]
    candidate = _candidate(y, source)
    evidence = _evidence(rows)
    report = topology.diagnose(candidate, evidence)
    check = next(d for d in report.diagnostics if d.property == "closed_subsystem")
    edits = []
    if check.status == "conditional_conflict":
        witness = check.witnesses[0]
        for result in generate_repairs(
            candidate,
            evidence,
            y,
            allowed_sources=evidence.context.external_inputs,
            pair=witness.trajectories,
            time=witness.times[0],
        ):
            if (
                result.status == "distinguishes"
                and not result.remaining_conflicts
                and not result.unresolved_pairs
            ):
                edits.append(result.edit.model_dump(mode="json"))
    plan = revision_rehearsal.diagnose(contract, rows)
    return {
        "training": rows,
        "required_path": path,
        "specification_screen": screen["status"],
        "obligations": plan["obligations"],
        "candidate": check.model_dump(mode="json"),
        "distinguishing_edits": edits,
        "added_requirements": plan["revised"]["required_paths"][1:],
    }


def run(root: Path) -> dict:
    """One small deterministic checkpoint. Repeated invocations verify equality."""
    base, rows = example()
    exclusive = base | {
        "forbidden_paths": [
            {"source": u, "target": base["targets"][0]}
            for u in base["external_inputs"]
            if u not in base["required_inputs"]
        ]
    }
    return sealed_write(
        root / "open-specification.json",
        {
            "protocol": "open-requirement-control-1",
            "training_only": True,
            "isolated": examine(base, rows),
            "covarying": examine(*example(covary=True)),
            "different_initial": examine(*example(unequal_start=True)),
            "exclusive": integrated_specification.assess(exclusive, rows),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    with _lock(args.root):
        receipt = run(args.root)
    for name in ("isolated", "covarying", "different_initial"):
        case = receipt[name]
        print(name, case["candidate"]["status"], case["added_requirements"])
    print("exclusive", receipt["exclusive"]["status"])
