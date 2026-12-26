"""Public wording and formal readings of every presentation.

One system has one scientific requirement. It is the same sentence structure, the
same value constraints and the same formal mechanism in every tier and rendering,
so a comparison across tiers changes only which channels are measured, and a
comparison across renderings changes only names (``renamed``) or names and units
(``anonymous``). The reading contains the strongest graph statement that the text
supports. What a graph cannot certify is listed separately by ``clause_audit``.
"""

from __future__ import annotations

from autoformalism.benchmarks.expansion.candidates import rendering, tier_outputs
from autoformalism.benchmarks.expansion.systems import DOMAIN_WORDS, System
from autoformalism.research import formal_contract
from autoformalism.research.formal_task import Task

INPUT_SENTENCE = (
    "All external inputs are continuous piecewise-linear functions through the "
    "supplied time/value knots. Every input corner is included; the table defines the "
    "full schedule between samples. Use these supplied inputs in continuous-time "
    "equations; do not apply state jumps or reinterpret rate samples as event amounts."
)
AVAILABILITY = (
    "All listed inputs and supplied auxiliary trajectories are available over each "
    "observation horizon. No unlisted observed trajectory may be assumed "
    "available.\n\nSupplied auxiliaries may be used directly in target equations and "
    "need not be modeled dynamically unless the candidate elects to treat them as "
    "modeled states.\n\nThe candidate is not required to use every auxiliary, but it "
    "must identify the channels it uses and explain their roles. Latent states may be "
    "introduced subject to Section C."
)
SECTIONS_C_TO_F = "\n".join(
    [
        "C. Modeling requirements",
        "",
        (
            "1. Propose an explicit continuous-time model that generates every target "
            "channel."
        ),
        (
            "2. Include a finite-dimensional causal representation of every "
            "task-required mechanism."
        ),
        "3. Use globally shared equations and parameters across trajectories.",
        (
            "4. Latent states may be introduced when scientifically useful, but every "
            "modeled state must have an explicit governing equation and a causal "
            "initialization from available information."
        ),
        (
            "5. Required mechanisms may not be represented as free time series, "
            "per-time fitted values, unconstrained residuals, lookup tables, or "
            "functions of future observations."
        ),
        (
            "6. Every right-hand side and generated process must have an explicit "
            "analytic form. Arbitrary neural-network vector fields are not allowed."
        ),
        (
            "7. Explain how selected inputs, auxiliaries, states, and generated "
            "processes contribute to each target equation."
        ),
        (
            "8. Keep the model parsimonious and task-sufficient rather than "
            "reconstructing mechanisms unrelated to the stated objective."
        ),
        "",
        "D. Constraints and plausibility requirements",
        "",
        (
            "Causality: every generated mechanism must depend only on present and past "
            "inputs, available channels, and modeled states."
        ),
        (
            "Intervention consistency: the same mechanism and parameters should apply "
            "across input timings, magnitudes, and trajectories."
        ),
        (
            "Dynamic plausibility: delayed or persistent mechanisms should have "
            "explicit initialization and timescales, and transient contributions "
            "should return toward baseline when appropriate."
        ),
        (
            "State constraints: quantities declared as nonnegative should remain "
            "nonnegative; signed deviations and net rates must be identified."
        ),
        (
            "Balance consistency: source, sink, and exchange terms must have coherent "
            "signs, scaling, and interpretations."
        ),
        (
            "Well-posedness: the equations should generate unique, finite trajectories "
            "under the supplied and unseen admissible conditions."
        ),
        "",
        "E. Intended use",
        "",
        (
            "The model will be used to explain the stated mechanisms and to predict "
            "complete responses under new input schedules and initial conditions. "
            "Favor a model whose states and terms retain a stable scientific "
            "interpretation across these conditions, not merely a local curve fit."
        ),
        "",
        "F. Required response",
        "",
        "Return, in order:",
        (
            "1. A state and process list with observed/latent status, units or "
            "relative scaling, and functional roles."
        ),
        (
            "2. One explicit governing equation for every modeled state and an "
            "analytic definition for every generated process."
        ),
        "3. The governing or observation equation for every target channel.",
        (
            "4. A description of each task-required mechanism, including its inputs, "
            "states or processes, and connection to the targets."
        ),
        "5. The exact external-input encoding and use of supplied auxiliaries.",
        "6. Observation mappings from modeled quantities to measured targets.",
        "7. Initial conditions, parameter restrictions, and state constraints.",
        (
            "8. Concise checks for causality, intervention consistency, dynamic "
            "plausibility, constraints, balance consistency, and well-posedness."
        ),
    ]
)

LABELS = ("primary output", "second output", "third output", "fourth output")


def preparation_text(system: System, tier: str, naming: str = "named") -> str:
    """Shared-preparation contract; only the named rendering mentions the domain."""
    single = len(tier_outputs(system, tier)) == 1
    start = (
        "The measured initial output may vary and must initialize the output."
        if single
        else (
            "The measured initial value of each target may vary and must initialize "
            "that target."
        )
    )
    first = (
        "Before every run, the system is returned to the same reproducible internal "
        "preparation."
    )
    if naming == "named" and system.key == "A8":
        first = (
            "Every run starts from the same reproducible initial state of the "
            "population."
        )
    elif naming == "named" and system.key == "chemotaxis":
        first = (
            "Before every run, the cells are adapted to zero attractant by the same "
            "reproducible protocol."
        )
    return (
        f"{first} Unobserved initial quantities are shared across runs; their values "
        f"and the internal dimension are not supplied. {start} There is no unrecorded "
        "prehistory or trajectory-specific hidden preparation."
    )


def _channel_lines(system: System, naming: str, tier: str) -> tuple[list, list]:
    """Channel inventory. Value constraints are stated in every rendering."""
    names = rendering(system, tier, naming)
    targets, inputs = [], []
    for i, k in enumerate(tier_outputs(system, tier)):
        q = system.quantity(k)
        what = q.description if naming == "named" else LABELS[i]
        unit = "" if naming == "anonymous" else f" [unit: {q.unit}]"
        targets.append(f"- {names[k]}(t): {what}, {DOMAIN_WORDS[q.domain]}{unit}")
    for q in system.inputs:
        what = q.description if naming == "named" else "externally imposed command"
        unit = "" if naming == "anonymous" else f" [unit: {q.unit}]"
        inputs.append(f"- {names[q.key]}(t): {what}{unit}")
    return targets, inputs


def prompt(system: System, naming: str, tier: str) -> str:
    """Six-section task text. The changed law has no wording of its own."""
    target_lines, input_lines = _channel_lines(system, naming, tier)
    if naming == "named":
        subject = system.named_context
        source = "its commanded inputs and measured outputs"
        clauses = system.clause_named
    else:
        subject = "an unfamiliar system"
        source = "its command signals and measured telemetry"
        clauses = system.clause_anonymous
    clock = (
        "Time is in arbitrary units."
        if naming == "anonymous"
        else f"Time is measured in {system.time_unit}."
    )
    many = len(clauses) > 1
    a = "\n".join(
        [
            "A. Task specification",
            "",
            f"You are constructing a reduced mechanistic model of {subject} from "
            f"{source}.",
            "The primary objective is to recover the following task-required "
            f"{'mechanisms' if many else 'mechanism'}:",
            *[f"- {c}." for c in clauses],
            "",
            "The dimensionality and internal representation of "
            f"{'these mechanisms are' if many else 'this mechanism is'} not specified "
            "and must be inferred.",
            "",
            "The model should be task-sufficient and parsimonious rather than "
            "attempting to reconstruct the complete underlying system or introducing "
            "mechanisms not needed for the stated objective.",
        ]
    )
    b = "\n".join(
        [
            "B. Available data",
            "",
            "For each trajectory, the following dynamic channels are provided.",
            "",
            "Target channels:",
            *target_lines,
            "",
            "Supplied auxiliaries:",
            "- none",
            "",
            "Declared external inputs:",
            *input_lines,
            INPUT_SENTENCE,
            "",
            AVAILABILITY,
            "",
            clock,
            "",
            "Preparation and initialization:",
            preparation_text(system, tier, naming),
        ]
    )
    return f"{a}\n\n{b}\n\n{SECTIONS_C_TO_F}\n"


def formal_reading(system: System, naming: str, tier: str) -> dict:
    """Structured task for the frozen interface, validated against its schema.

    The mechanisms do not depend on the tier or the rendering. Units follow the
    text; value constraints are in every text and therefore in every reading.
    """
    names = rendering(system, tier, naming)
    channels = []
    for k in tier_outputs(system, tier):
        q = system.quantity(k)
        channels.append(
            {
                "name": names[k],
                "role": "targets",
                "unit": "" if naming == "anonymous" else q.unit,
                "domain": q.domain,
            }
        )
    for q in system.inputs:
        channels.append(
            {
                "name": names[q.key],
                "role": "external_inputs",
                "unit": "" if naming == "anonymous" else q.unit,
                "use": "required",
            }
        )
    task = {
        "channels": channels,
        "initialization": "common_hidden_preparation",
        "mechanisms": [
            {"kind": kind, "source": names[source], "target": names[target]}
            for kind, source, target in system.requirements
        ],
        "interpolation": "piecewise_linear",
        "target_access": "initial_only",
        "supplied_histories": "inputs_and_auxiliaries",
        "parameters": "shared",
        "observation_error": "unspecified",
    }
    Task.model_validate(task)  # raises if the frozen schema cannot express it
    return task


def clause_audit(system: System) -> dict:
    """What the reading implies, what it leaves open and what the search assumes.

    A model can satisfy the graph and still contradict the open statements, so they
    are reported next to graph satisfaction and never folded into it.
    """
    task = Task.model_validate(formal_reading(system, "named", "hard"))
    contract = formal_contract.construction(task)
    parts = [
        {"statement": p.statement, "kind": p.kind, "evidence": p.evidence}
        for p in system.clause_parts
    ]
    flags = [p.implied_by_graph for p in system.clause_parts]
    return {
        "mechanisms": [list(r) for r in system.requirements],
        "implied_by_graph": [p for p, f in zip(parts, flags, strict=True) if f],
        "needs_separate_evidence": [
            p for p, f in zip(parts, flags, strict=True) if not f
        ],
        "extra_search_assumptions": list(dict.fromkeys(contract["assumptions"])),
        "requirements_same_in_every_tier_and_rendering": True,
    }


def citations(text: str) -> dict:
    """Line references that a reviewer can check, in the frozen catalog's format."""
    lines = text.splitlines()

    def where(*starts: str) -> list[int]:
        return [i for i, s in enumerate(lines, 1) if s.startswith(starts)]

    section = lines.index("B. Available data") + 1
    return {
        "inventory": [
            i
            for i in where("- v", "- u", "- ")
            if i > section and "(t): " in lines[i - 1]
        ],
        "signals": where(
            "All external inputs are continuous",
            "All listed inputs and supplied",
            "Supplied auxiliaries may be used",
        ),
        "initialization": [lines.index("Preparation and initialization:") + 2],
        "requirements": [i for i in where("- ") if i < section],
    }


def catalog(presentations: list[tuple[System, str, str]]) -> dict:
    """Readings bound to document digests, as the frozen intake expects them."""
    from hashlib import sha256

    readings = {}
    policy = {}
    fields = ("channels", "initialization", "mechanisms")
    for system, naming, tier in presentations:
        text = prompt(system, naming, tier)
        digest = sha256(text.encode()).hexdigest()
        if digest in readings:
            continue
        task = formal_reading(system, naming, tier)
        policy = {k: v for k, v in task.items() if k not in fields}
        readings[digest] = {
            "sources": [digest],
            "citations": citations(text),
            "review": (
                "Reading by the benchmark author. It has not had external review. "
                "Signs, a missing bypass, the identity of a hidden state and an actual "
                "return to baseline are not implied by it."
            ),
            **{k: task[k] for k in fields},
        }
    return {"version": 1, "policy": policy, "readings": list(readings.values())}
