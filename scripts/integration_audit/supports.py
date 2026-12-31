"""Exercise the older minimal-source-set logic on the new public role catalogue.

This offline adapter is for the dense, clean, linearly interpolated contract.
The graph's declared external ancestors come from the audited process equations.
All supplied measured starts and fixed covariates are conservatively available.
Nothing here edits a candidate, supplies a fitted signal or selects a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from autoformalism.data import DatasetSplit, SplitName, Trajectory
from autoformalism.expressions import ValidationContext
from autoformalism.search import preproposal_screen as old
from autoformalism.search import topology_compatibility as proof
from scripts.independent_verifier.training import Training


def _catalogue(t: Training):
    if (
        t.noisy
        or not t.measured.all()
        or t.brief.task.initialization != "common_hidden_preparation"
        or t.brief.task.parameters != "shared"
        or t.brief.task.interpolation != "piecewise_linear"
    ):
        raise ValueError("Unsupported assumption in root audit")
    first = t.rows[0]
    fixed = tuple(sorted(first["covariates"]))
    names = t.brief.keys
    supplied = [a for a in t.brief.u if names[a] not in fixed]
    channels = set(first["inputs"]) | set(first["auxiliaries"])
    if not {names[a] for a in supplied} <= channels:
        raise ValueError("Missing external schedule")
    if len(supplied) > 16:
        raise ValueError("Exact minimal-set enumeration outside the original budget")
    # Use stable aliases for external schedules and all measured outputs.
    # Regard both permitted inputs and permitted auxiliaries as varying forcing.
    constants = {f"fixed{i}": name for i, name in enumerate(fixed)}
    context = ValidationContext(
        targets=tuple(t.brief.y),
        external_inputs=tuple(supplied),
        fixed_covariates=tuple(constants),
    )
    rows = []
    for row in t.rows:
        forcing = row["inputs"] | row["auxiliaries"]
        if set(row["covariates"]) != set(fixed):
            raise ValueError("Inconsistent fixed context")
        rows.append(
            Trajectory(
                trajectory_id=row["trajectory_id"],
                time=np.array(row["time"], dtype=float),
                targets={a: np.array(row["targets"][names[a]]) for a in t.brief.y},
                external_inputs={a: np.array(forcing[names[a]]) for a in supplied},
                auxiliaries={},
                fixed_covariates={
                    k: row["covariates"][v] for k, v in constants.items()
                },
                derivatives={},
            )
        )
    contract = proof.EvidenceContract(
        provenance="Clean public training. Conditional on a unique reset-free ODE.",
        dependencies_exhaustive=True,
        shared_parameters=True,
        open_loop=True,
        reset_impulse_free=True,
        uniqueness_assumed=True,
        interpolation=dict.fromkeys(supplied, "linear_complete_knots"),
        absolute_error_bounds=dict.fromkeys([*t.brief.y, *supplied, *constants], 0.0),
        initial_rules={
            y: proof.InitialRule(mode="observed_initial") for y in t.brief.y
        },
    )
    train = DatasetSplit(SplitName.TRAIN, tuple(rows), "see-recomputed-evidence-digest")
    return proof.build_evidence(train, context, contract)


@dataclass(frozen=True)
class Catalogue:
    tables: dict[str, old.ScreenResult]

    @classmethod
    def from_training(cls, t: Training, *, half_gap_sd: float = 0.01):
        """Construct one set of constraints per target, without any fitted point."""
        if not isfinite(half_gap_sd) or half_gap_sd < 0:
            raise ValueError("Expected a nonnegative gap")
        ev = _catalogue(t)
        fixed = ev.context.targets + ev.context.fixed_covariates
        return cls(
            {
                y: old.screen_target(
                    ev,
                    y,
                    histories=ev.context.external_inputs,
                    initials=fixed,
                    required_initials=fixed,
                    minimum_target_gap=2 * half_gap_sd * t.data.info["sd"][name],
                )
                for y, name in t.brief.keys.items()
                if y in t.brief.y
            }
        )

    def report(self) -> dict:
        """Only algebraic constraints and witnesses. Never infer a missing edge."""
        return {
            y: {
                "scope": table.evidence_sha256,
                "status": table.status,
                "noncomparable_pairs": len(table.noncomparable_pairs),
                "subsets": table.subsets_examined,
                "minimal": [list(c.options) for c in table.candidates],
                "constraints": old.source_constraints(
                    table,
                    tuple(v.removeprefix("history:") for v in table.optional_options),
                )["must_have_groups"],
            }
            for y, table in self.tables.items()
        }

    def check(self, y: str, visible: frozenset[str]) -> dict:
        """Evaluate only external source support. Do not require a direct edge."""
        names = tuple("history:" + k for k in sorted(visible))
        table = self.tables[y]
        result = old.assess_options(table, names)
        if result.status == "contradicted" and any(
            set(c.options) <= set(names) for c in table.candidates
        ):
            raise ValueError("Contradiction despite covering every witness")
        return {
            "visible": sorted(visible),
            "status": result.status,
            "pairs": result.conflicting_pairs,
            "open": result.unresolved_pairs,
        }
