"""Compile data-nominated relaxation edits as ordinary fitting candidates."""

from __future__ import annotations

from collections.abc import Mapping

from autoformalism.expressions import (
    ModelValidationError,
    RuntimeExpressionError,
    ValidationContext,
    compile_candidate,
)
from autoformalism.expressions.compiler import SAFE_DIVISION_EPSILON
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.research.equilibrium_graph import (
    graph_from_candidate,
    parse_relaxation,
)
from autoformalism.research.equilibrium_revision import Calibration, Revision
from autoformalism.schemas import CandidateModel


def _fresh(stem: str, occupied: set[str]) -> str:
    """Choose a valid deterministic identifier outside every existing namespace."""
    name = stem
    i = 0
    while name in occupied:
        i += 1
        name = f"{stem}_{i}"
    occupied.add(name)
    return name


def _activation(source: str, rev: Revision, cal: Calibration) -> str:
    """Build the positive part using the compiler's two-argument maximum."""
    if rev.source not in cal.references:
        raise ValueError("The nominated source has no training calibration")
    scale = float(cal.source_scales[rev.source])
    if scale < SAFE_DIVISION_EPSILON:
        raise ValueError(
            "The compiler's division guard exceeds the trained source scale"
        )
    reference = repr(float(cal.references[rev.source]))
    diff = (
        f"({source} - {reference})"
        if rev.direction == 1
        else f"({reference} - {source})"
    )
    return f"max(0, {diff} / {scale!r})"


def _materialize(
    parent: CandidateModel,
    target: str,
    rev: Revision,
    note: dict,
    slot: dict,
    context: ValidationContext,
    observed: Mapping[str, str],
) -> CandidateModel:
    if not note["eligible"] or slot["kind"] != "relaxation" or not slot["nonnegative"]:
        raise ValueError("Target lacks an editable nonnegative relaxation")
    witness = {"fixed": "needs_rest", "modulated": "needs_dip", "pulse": "needs_rise"}[
        rev.kind
    ]
    if not note["evidence"][witness]:
        raise ValueError("No training witness for this operator")
    cal = Calibration(**note["calibration"])
    payload = parent.model_dump(mode="json")
    eq = next(eq for eq in payload["state_equations"] if eq["state"] == target)
    lag = parse_relaxation(eq["rhs"], target)
    if lag is None:
        raise ValueError("The parent RHS is outside the supported grammar")
    drive = lag.source
    if lag.fixed_level is not None:
        drive = f"max({lag.fixed_level!r}, {drive})"
    occupied = {x.name for x in (*parent.parameters, *parent.states, *parent.processes)}
    occupied.update(
        (
            *context.forcing_channels,
            *context.targets,
            *context.unavailable_observed_channels,
            context.time_symbol,
        )
    )

    def parameter(stem: str, role: str) -> str:
        name = _fresh(stem, occupied)
        payload["parameters"].append({"name": name, "scope": "global", "role": role})
        return name

    if rev.kind == "fixed":
        if lag.fixed_level is not None or cal.level <= 0:
            raise ValueError(
                "A new fixed level requires a bare lag and positive rest level"
            )
        drive = f"max({float(cal.level)!r}, {drive})"
    elif rev.kind == "modulated":
        if (
            lag.fixed_level is None
            or lag.fixed_level <= 0
            or rev.source not in slot["sources"]
        ):
            raise ValueError(
                "Modulation needs a positive parent floor and an admissible source"
            )
        gain = parameter("equilibrium_gain", "nonnegative_coefficient")
        activation = _activation(rev.source, rev, cal)
        floor = f"{lag.fixed_level!r} * exp(-{gain} * {activation})"
        drive = f"max({floor}, {lag.source})"
    else:
        if context.forbid_latent_states or rev.source not in slot["pulse_sources"]:
            raise ValueError(
                "The public contract forbids this latent state or initializer source"
            )
        # A candidate state can have a different identifier from its measured
        # channel. At t0 the initializer reads the latter, in the same units.
        initial = observed.get(rev.source, rev.source)
        if initial not in context.forcing_channels | set(context.targets):
            raise ValueError(
                "The initial source lacks an accessible time-zero observation"
            )
        pulse = _fresh("equilibrium_pulse", occupied)
        tau = parameter("pulse_time_constant", "time_constant")
        gain = parameter("pulse_gain", "nonnegative_coefficient")
        activation = _activation(initial, rev, cal)
        unit = next(s.unit for s in parent.states if s.name == target)
        payload["states"].append({"name": pulse, "kind": "latent", "unit": unit})
        payload["state_equations"].append({"state": pulse, "rhs": f"-{pulse} / {tau}"})
        payload["initial_conditions"].append(
            {
                "state": pulse,
                "scope": "global",
                "expression": f"{gain} * {float(cal.target_scale)!r} * {activation}",
            }
        )
        payload["constraints"].append(
            {
                "subject": pulse,
                "kind": "nonnegative",
                "source": "deterministic",
                "enforcement": "hard",
            }
        )
        drive = f"({drive} + {pulse})"
    eq["rhs"] = f"({drive} - {target}) / {lag.time_constant}"
    payload["parent_candidate_id"] = parent.candidate_id
    payload["change_summary"] = f"Apply {rev.kind} production revision to {target}"
    payload["candidate_id"] = f"equilibrium_{content_sha256(payload)[:24]}"
    child = CandidateModel.model_validate(payload)
    compile_candidate(child, context)
    return child


def materialize_nominated(
    candidate: CandidateModel | dict,
    metadata: dict,
    notes: dict,
    context: ValidationContext | dict,
) -> list[dict]:
    """Recheck each nominated edit under the input model's public permissions.

    The normal entry point supplies notes from its training-only scan. A failed
    proposal retains its reason, and is never returned as a runnable model.
    """
    parent = CandidateModel.model_validate(candidate)
    context = ValidationContext.model_validate(context)
    graph = graph_from_candidate(parent, **metadata)
    rows = []
    try:
        observed = compile_candidate(parent, context).direct_state_observation_channels
        parent_error = None
    except (ModelValidationError, RuntimeExpressionError) as exc:
        observed, parent_error = {}, str(exc)
    for target, note in sorted(notes.items()):
        for record in note["revisions"]:
            row = {
                "target": target,
                "revision": record,
                "candidate": None,
                "reason": None,
            }
            try:
                if parent_error:
                    raise ValueError(f"Parent failed admission: {parent_error}")
                child = _materialize(
                    parent,
                    target,
                    Revision(**record),
                    note,
                    graph[target],
                    context,
                    observed,
                )
                row.update(status="compiled", candidate=child.model_dump(mode="json"))
            except (
                ValueError,
                TypeError,
                KeyError,
                ModelValidationError,
                RuntimeExpressionError,
            ) as exc:
                row.update(status="inadmissible", reason=str(exc))
            rows.append(row)
    return rows
