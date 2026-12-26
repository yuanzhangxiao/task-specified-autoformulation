"""Reference laws as project candidates, for the export round trip.

The round trip reads an exported public split through the project's schema and
reader, then integrates the reference law with the project's own compiler,
linear-input forcing and simulator. Agreement shows that writer and reader use
the same input convention, preparation and observation map.
"""

from __future__ import annotations

import re

import numpy as np

from autoformalism.benchmarks.expansion.observe import SparseSplit, trajectories
from autoformalism.benchmarks.expansion.systems import System
from autoformalism.expressions import ValidationContext, compile_candidate
from autoformalism.fitting import FitConfig, simulate_trajectory
from autoformalism.schemas import CandidateModel
from autoformalism.schemas.public_fitting import PublicSplit

REPLAY = FitConfig(
    integration_method="DOP853", relative_tolerance=1e-10, absolute_tolerance=1e-12
)


TIERS = ("hard", "easy", "swap")
NAMINGS = ("named", "anonymous", "renamed")


def tier_outputs(system: System, tier: str) -> tuple[str, ...]:
    """Measured channels. Every tier starts with the same primary output."""
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    outputs = getattr(system, tier)
    if not outputs:
        raise ValueError(f"{system.key} has no {tier} tier")
    return outputs


def rendering(system: System, tier: str, naming: str) -> dict[str, str]:
    """Public channel names; neutral names follow declaration order."""
    targets = tier_outputs(system, tier)
    inputs = [q.key for q in system.inputs]
    if naming == "named":
        return {k: k for k in (*targets, *inputs)}
    if naming not in NAMINGS:
        raise ValueError(f"naming must be one of {NAMINGS}")
    names = {k: f"v{i + 1:02d}" for i, k in enumerate(targets)}
    names.update({k: f"u{i + 1:02d}" for i, k in enumerate(inputs)})
    return names


def _substitute(expression: str, names: dict[str, str]) -> str:
    keys = sorted(names, key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, keys)) + r")\b")
    return pattern.sub(lambda m: names[m.group(1)], expression)


def candidate(
    system: System,
    law: str,
    tier: str,
    naming: str,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> tuple[CandidateModel, ValidationContext]:
    """Exact reference law with inlined constants and the shared preparation.

    ``bounds`` declares the commanded range of each public input, which lets the
    validator certify domains such as a positive logarithm argument.
    """
    public = rendering(system, tier, naming)
    targets = tier_outputs(system, tier)
    internal = {q.key: f"s{i + 1}" for i, q in enumerate(system.states)}
    symbols = {**internal, **{q.key: public[q.key] for q in system.inputs}}
    equations = {k: _substitute(v, symbols) for k, v in system.expressions(law).items()}
    observations = {
        k: _substitute(system.output_expressions()[k], symbols) for k in targets
    }
    direct = {k for k in targets if observations[k] == internal.get(k)}
    prep = system.preparation(law)
    states, initials = [], []
    for i, q in enumerate(system.states):
        observed = q.key in direct
        states.append(
            {
                "name": internal[q.key],
                "kind": "observed" if observed else "latent",
                "unit": q.unit,
                "description": q.description,
            }
        )
        if observed:  # causal initial observation: the measured reading at time zero
            initials.append(
                {
                    "state": internal[q.key],
                    "scope": "global",
                    "expression": public[q.key],
                }
            )
        else:  # shared preparation, never fitted per event
            initials.append(
                {
                    "state": internal[q.key],
                    "scope": "global",
                    "fixed_value": float(prep[i]),
                }
            )
    model = CandidateModel.model_validate(
        {
            "candidate_id": f"reference_{system.key}_{law}_{tier}_{naming}".lower(),
            "parent_candidate_id": None,
            "change_summary": "Reference law for the export round trip.",
            "states": states,
            "state_equations": [
                {"state": internal[q.key], "rhs": equations[q.key]}
                for q in system.states
            ],
            "parameters": [],
            "initial_conditions": initials,
            "observation_mappings": [
                {"channel": public[k], "expression": observations[k]} for k in targets
            ],
        }
    )
    context = ValidationContext(
        targets=tuple(public[k] for k in targets),
        external_inputs=tuple(public[q.key] for q in system.inputs),
        forcing_bounds=bounds or {},
    )
    return model, context


def project_replay(
    system: System, law: str, tier: str, naming: str, split: PublicSplit | SparseSplit
) -> dict:
    """Integrate the reference candidate on every row; compare every observed target.

    A sparse split is integrated on its complete forcing clock and compared only
    where a reading exists.
    """
    names = rendering(system, tier, naming)
    bounds = {}
    for q in system.inputs:
        values = np.concatenate(
            [np.asarray(r.external_inputs[names[q.key]]) for r in split.rows]
        )
        bounds[names[q.key]] = (float(values.min()), float(values.max()))
    model, context = candidate(system, law, tier, naming, bounds)
    compiled = compile_candidate(model, context)
    worst: dict[str, float] = dict.fromkeys(context.targets, 0.0)
    failures, compared = [], 0
    for row, observed in trajectories(split):
        result = simulate_trajectory(compiled, row, {}, {}, REPLAY)
        if not result.success:
            failures.append(row.trajectory_id)
            continue
        for name in context.targets:
            gap = np.abs(result.predictions[name] - row.targets[name])[observed]
            worst[name] = max(worst[name], float(gap.max()))
            compared += int(observed.sum())
    return {
        "max_abs_difference": worst,
        "failed_rows": failures,
        "rows": len(split.rows),
        "readings_compared": compared,
    }
