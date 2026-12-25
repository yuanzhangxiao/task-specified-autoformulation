"""Public/private packaging, prompts, formal readings and manifests (development).

Development only: nothing here publishes a release. Public files contain only
declared channels, knots, starts and the task text. Private files hold the law,
hidden trajectories, held-out events, matched controls and the withheld
consequence, and must stay with the scoring side.
"""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import seal
from autoformalism.benchmarks.expansion import consequences
from autoformalism.benchmarks.expansion.candidates import rendering, tier_outputs
from autoformalism.benchmarks.expansion.events import KNOTS, Event, events
from autoformalism.benchmarks.expansion.simulate import (
    REFERENCE,
    Run,
    initial_states,
    integrate,
)
from autoformalism.benchmarks.expansion.systems import System
from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.research.formal_task import Task
from autoformalism.schemas.public_fitting import PublicSplit

PROTOCOL = "phase-c-expansion-dev-1"
INPUT_CONTRACT = "continuous-rates-1"
PACKAGE = Path(__file__).resolve().parent

INPUT_SENTENCE = (
    "All external inputs are continuous piecewise-linear functions through the "
    "supplied "
    "time/value knots. Every input corner is included; the table defines the full "
    "schedule "
    "between samples. Use these supplied inputs in continuous-time equations; do not "
    "apply "
    "state jumps or reinterpret rate samples as event amounts."
)
AVAILABILITY = (
    "All listed inputs and supplied auxiliary trajectories are available over each "
    "observation horizon. No unlisted observed trajectory may be assumed available.\n\n"
    "Supplied auxiliaries may be used directly in target equations and need not be "
    "modeled "
    "dynamically unless the candidate elects to treat them as modeled states.\n\n"
    "The candidate is not required to use every auxiliary, but it must identify the "
    "channels "
    "it uses and explain their roles. Latent states may be introduced subject to "
    "Section "
    "C."
)
SECTIONS_C_TO_F = "\n".join(
    [
        "C. Modeling requirements",
        "",
        (
            "1. Propose an explicit continuous-time model that generates every "
            "target channel."
        ),
        (
            "2. Include a finite-dimensional causal representation of every "
            "task-required mechanism."
        ),
        "3. Use globally shared equations and parameters across trajectories.",
        (
            "4. Latent states may be introduced when scientifically useful, but "
            "every modeled state must have an explicit governing equation and a "
            "causal initialization from available information."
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
            "Causality: every generated mechanism must depend only on present and "
            "past inputs, available channels, and modeled states."
        ),
        (
            "Intervention consistency: the same mechanism and parameters should "
            "apply across input timings, magnitudes, and trajectories."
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
            "Balance consistency: source, sink, and exchange terms must have "
            "coherent signs, scaling, and interpretations."
        ),
        (
            "Well-posedness: the equations should generate unique, finite "
            "trajectories under the supplied and unseen admissible conditions."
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

# Formal readings by internal key; renamed per presentation. "feedback" is the
# frozen persistent_nonlinear_feedback route (one driver, one target).
FORMAL = {
    "A1": {
        "hard": [("delayed_path", "F6P_supply", "ADP")],
        "easy": [("delayed_path", "F6P_supply", "ADP")],
    },
    "A2": {
        "hard": [("feedback", "feed_rate", "iodide")],
        "easy": [
            ("path", "feed_rate", "iodide"),
            ("path", "chlorine_dioxide", "iodide"),
            ("path", "iodide", "chlorine_dioxide"),
        ],
    },
    "A3": {
        "hard": [("feedback", "bias_current", "voltage")],
        "easy": [
            ("path", "bias_current", "voltage"),
            ("path", "phase", "voltage"),
            ("path", "voltage", "phase"),
        ],
    },
    "A4": {
        "hard": [("feedback", "nutrient_supply", "nutrient")],
        "easy": [
            ("path", "nutrient_supply", "nutrient"),
            ("path", "oxygen", "nutrient"),
            ("path", "nutrient", "oxygen"),
        ],
    },
    "A5": {
        "hard": [("delayed_path", "Y_supply", "X")],
        "easy": [("delayed_path", "Y_supply", "X")],
    },
    "A6": {
        "hard": [("delayed_path", "pump_rate", "photon_number")],
        "easy": [("delayed_path", "pump_rate", "photon_number")],
    },
    "A7": {
        "hard": [
            ("memory", "left_stimulus", "left_percept"),
            ("memory", "right_stimulus", "right_percept"),
            ("path", "right_percept", "left_percept"),
            ("path", "left_percept", "right_percept"),
        ],
        "easy": [
            ("memory", "left_stimulus", "left_percept"),
            ("memory", "right_stimulus", "right_percept"),
            ("path", "right_percept", "left_percept"),
            ("path", "left_percept", "right_percept"),
            ("path", "left_adaptation", "left_percept"),
            ("path", "right_adaptation", "right_percept"),
        ],
    },
    "A8": {
        "hard": [("delayed_path", "contact_level", "infectious_fraction")],
        "easy": [("delayed_path", "contact_level", "infectious_fraction")],
    },
    "chemotaxis": {
        "hard": [("memory", "attractant", "kinase_activity")],
        "easy": [
            ("memory", "attractant", "kinase_activity"),
            ("path", "methylation_level", "kinase_activity"),
        ],
    },
}
NOT_CERTIFIED = {
    "A1": [
        "conversion role of the internal pool (a path does not certify a particular "
        "flux)"
    ],
    "A2": ["inhibitory sign and the responsiveness of the internal quantity to iodide"],
    "A3": ["restoring sign and periodic dependence on the accumulated phase"],
    "A4": ["depletion of the internal quantity by the same consumption"],
    "A5": ["conversion role of the internal pool"],
    "A6": ["amplification of the photon number by the internal population"],
    "A7": ["weakening sign of adaptation", "inhibitory sign of the cross-coupling"],
    "A8": ["decline of transmission as an internal source is depleted"],
    "chemotaxis": ["return of activity toward its pre-stimulus level"],
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_identity() -> dict[str, str]:
    """Digest of every generator source file, recorded in private keys and manifests."""
    return {p.name: file_sha256(p) for p in sorted(PACKAGE.glob("*.py"))}


def condition(system: System, law: str, naming: str, tier: str) -> str:
    return f"{system.key}_{law}_{naming}_{tier}"


def benchmark_id(system: System, law: str, naming: str, tier: str) -> str:
    return f"phase_c_expansion_{system.key.lower()}_{law}_{naming}_{tier}_v1"


def preparation_text(system: System, tier: str, naming: str = "named") -> str:
    """Shared-preparation contract; anonymous renderings never name the domain."""
    single = len(tier_outputs(system, tier)) == 1
    start = (
        "The measured initial output may vary and must initialize the output."
        if single
        else (
            "The measured initial value of each target may vary and must "
            "initialize that target."
        )
    )
    if naming == "anonymous":
        first = (
            "Before every run, the system is returned to the same reproducible "
            "internal "
            "preparation."
        )
    elif system.key == "A8":
        first = (
            "Every run starts from the same reproducible initial state of the "
            "population."
        )
    elif system.key == "chemotaxis":
        first = (
            "Before every run, the cells are adapted to zero attractant by the same "
            "reproducible "
            "protocol."
        )
    else:
        first = (
            "Before every run, the system is returned to the same reproducible "
            "internal "
            "preparation."
        )
    return (
        f"{first} Unobserved initial quantities are shared across runs; their values "
        "and "
        "the "
        f"internal dimension are not supplied. {start} There is no unrecorded "
        "prehistory "
        "or "
        "trajectory-specific hidden preparation."
    )


def prompt(system: System, naming: str, tier: str) -> str:
    """Six-section task text; the changed law shares its presentation's wording."""
    names = rendering(system, tier, naming)
    targets = tier_outputs(system, tier)
    if naming == "named":
        intro = (
            "You are constructing a reduced mechanistic model of "
            f"{system.named_context} "
            "from its "
            "commanded inputs and measured outputs."
        )
        clauses = system.clause_named
        target_lines = [
            f"- {names[k]}(t): {system.quantity(k).description} "
            f"[{system.quantity(k).unit}]"
            for k in targets
        ]
        input_lines = [
            f"- {names[q.key]}(t): {q.description} [{q.unit}]" for q in system.inputs
        ]
        clock_line = f"Time is measured in {system.time_unit}."
    else:
        intro = (
            "You are constructing a reduced mechanistic model of an unfamiliar system "
            "from its "
            "command signals and measured telemetry."
        )
        clauses = system.clause_anonymous
        label = ["primary output", "second output", "third output", "fourth output"]
        target_lines = [f"- {names[k]}(t): {label[i]}" for i, k in enumerate(targets)]
        input_lines = [
            f"- {names[q.key]}(t): externally imposed command" for q in system.inputs
        ]
        clock_line = "Time is in arbitrary units."
    plural = "mechanisms" if len(clauses) > 1 else "mechanism"
    subject = "these mechanisms are" if len(clauses) > 1 else "this mechanism is"
    a = "\n".join(
        [
            "A. Task specification",
            "",
            intro,
            (
                "The primary objective is to recover the following task-required "
                f"{plural}:"
            ),
            *[f"- {c}." for c in clauses],
            "",
            (
                "The dimensionality and internal representation of "
                f"{subject} not specified and must be inferred."
            ),
            "",
            "The model should be task-sufficient and parsimonious rather than "
            "attempting "
            "to "
            "reconstruct the complete underlying system or introducing mechanisms not "
            "needed for "
            "the stated objective.",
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
            clock_line,
            "",
            "Preparation and initialization:",
            preparation_text(system, tier, naming),
        ]
    )
    return f"{a}\n\n{b}\n\n{SECTIONS_C_TO_F}\n"


def formal_reading(system: System, naming: str, tier: str) -> dict:
    """Structured task for the frozen interface; validated against its schema."""
    names = rendering(system, tier, naming)
    mechanisms = []
    feedback = False
    for kind, source, target in FORMAL[system.key][tier]:
        if kind == "feedback":
            feedback = True
            mechanisms.append(
                {
                    "kind": "persistent_nonlinear_feedback",
                    "source": names[source],
                    "target": names[target],
                }
            )
        else:
            mechanisms.append(
                {
                    "kind": kind,
                    "source": names.get(source, source),
                    "target": names[target],
                }
            )
    channels = []
    for k in tier_outputs(system, tier):
        q = system.quantity(k)
        domain = q.domain if naming == "named" and not feedback else "unspecified"
        channels.append(
            {
                "name": names[k],
                "role": "targets",
                "unit": q.unit if naming == "named" else "",
                "domain": domain,
            }
        )
    for q in system.inputs:
        channels.append(
            {
                "name": names[q.key],
                "role": "external_inputs",
                "unit": q.unit if naming == "named" else "",
                "use": "required",
            }
        )
    task = {
        "channels": channels,
        "initialization": "common_hidden_preparation",
        "mechanisms": mechanisms,
        "interpolation": "piecewise_linear",
        "target_access": "initial_only",
        "supplied_histories": "inputs_and_auxiliaries",
        "parameters": "shared",
        "observation_error": "unspecified",
    }
    Task.model_validate(task)  # raises if the frozen schema cannot express it
    return task


def public_rows(
    system: System, run: Run, chosen: list[Event], tier: str, naming: str
) -> list[dict]:
    names = rendering(system, tier, naming)
    rows = []
    for e in chosen:
        j = run.column(e.event_id)
        rows.append(
            {
                "trajectory_id": e.event_id,
                "time": run.time.tolist(),
                "targets": {
                    names[k]: run.outputs[k][j].tolist()
                    for k in tier_outputs(system, tier)
                },
                "auxiliaries": {},
                "external_inputs": {
                    names[q.key]: run.inputs[i, j].tolist()
                    for i, q in enumerate(system.inputs)
                },
                "fixed_covariates": {},
            }
        )
    return rows


def public_split(
    system: System, run: Run, manifest: list[Event], split: str, tier: str, naming: str
) -> PublicSplit:
    chosen = [e for e in manifest if e.split == split]
    rows = public_rows(system, run, chosen, tier, naming)
    return PublicSplit.model_validate(
        {
            "name": "train" if split == "train" else "val",
            "fingerprint": content_sha256(rows),
            "rows": rows,
        }
    )


def training_sd(system: System, run: Run, manifest: list[Event]) -> dict[str, float]:
    """Population SD over all clean training samples including starts."""
    train = [run.column(e.event_id) for e in manifest if e.split == "train"]
    return {k: float(run.outputs[k][train].std()) for k in system.easy}


def specification(system: System, law: str, naming: str, tier: str) -> dict:
    names = rendering(system, tier, naming)
    return {
        "benchmark_id": benchmark_id(system, law, naming, tier),
        "protocol": PROTOCOL,
        "input_contract": INPUT_CONTRACT,
        "interpolation": "piecewise_linear_through_knots",
        "targets": [names[k] for k in tier_outputs(system, tier)],
        "external_inputs": [names[q.key] for q in system.inputs],
        "auxiliaries": [],
        "fixed_covariates": [],
        "units": {names[k]: system.quantity(k).unit for k in names}
        if naming == "named"
        else {},
        "time_unit": system.time_unit if naming == "named" else "arbitrary",
        "clock": {
            "knots": KNOTS,
            "end": float(system.scale * 60 if system.key != "chemotaxis" else 600.0),
        },
        "preparation_contract": preparation_text(system, tier, naming),
        "public_prompt": prompt(system, naming, tier),
        "noise_sd_fraction": 0,
        "initial_observation_noise": 0,
        "test_released": False,
        "release_status": "development example; not released",
    }


def private_key(
    system: System, law: str, naming: str, tier: str, run: Run, manifest: list[Event]
) -> dict:
    """Everything the scorer needs and the learner must never see."""
    names = rendering(system, tier, naming)
    x0 = initial_states(system, law, manifest)
    trajectories = {}
    for j, e in enumerate(manifest):
        trajectories[e.event_id] = {
            "inputs": {
                q.key: run.inputs[i, j].tolist() for i, q in enumerate(system.inputs)
            },
            "states": {
                q.key: run.states[i, j].tolist() for i, q in enumerate(system.states)
            },
            "outputs": {k: run.outputs[k][j].tolist() for k in system.easy},
        }
    return {
        "protocol": PROTOCOL,
        "benchmark_id": benchmark_id(system, law, naming, tier),
        "system": system.key,
        "title": system.title,
        "law": law,
        "naming": naming,
        "tier": tier,
        "law_text": list(system.canonical_text)
        if law == "canonical"
        else [*system.canonical_text, "changed: " + system.changed_text],
        "provenance": system.provenance,
        "rendering": names,
        "hidden_quantities": [
            q.key for q in system.states if q.key not in tier_outputs(system, tier)
        ],
        "preparation": {
            q.key: float(v)
            for q, v in zip(system.states, system.preparation(law), strict=True)
        },
        "shift_unit": system.shift_unit(),
        "time": run.time.tolist(),
        "events": [
            {
                **e.as_json(),
                "initial_state": {
                    q.key: float(x0[i, j]) for i, q in enumerate(system.states)
                },
            }
            for j, e in enumerate(manifest)
        ],
        "trajectories": trajectories,
        "training_sd": training_sd(system, run, manifest),
        "withheld_consequence": consequences.evaluate(system, run, manifest),
        "generator": {
            "source_sha256": source_identity(),
            "numpy": np.__version__,
            "scipy": metadata.version("scipy"),
            "reference_solver": REFERENCE,
            "restart_at_every_knot": True,
        },
    }


def training_manifest(
    system: System, law: str = "canonical", naming: str = "named", tier: str = "hard"
) -> dict:
    """Public design of the 16 training events plus commitments to the clean payload."""
    manifest = events(system)
    run = integrate(system, law, manifest)
    names = rendering(system, tier, naming)
    split = public_split(system, run, manifest, "train", tier, naming)
    text = prompt(system, naming, tier)
    sd = training_sd(system, run, manifest)
    reading = formal_reading(system, naming, tier)
    return {
        "condition": condition(system, law, naming, tier),
        "benchmark_id": benchmark_id(system, law, naming, tier),
        "system": system.key,
        "title": system.title,
        "field": system.field_name,
        "law": law,
        "naming": naming,
        "tier": tier,
        "channels": {
            "targets": [
                {
                    "name": names[k],
                    "unit": system.quantity(k).unit,
                    "description": system.quantity(k).description,
                }
                for k in tier_outputs(system, tier)
            ],
            "external_inputs": [
                {"name": names[q.key], "unit": q.unit, "description": q.description}
                for q in system.inputs
            ],
            "auxiliaries": [],
            "hidden": [
                q.key for q in system.states if q.key not in tier_outputs(system, tier)
            ],
        },
        "permissions": {
            "targets": (
                "measured on the full forcing clock; training samples and every start "
                "are released"
            ),
            "external_inputs": (
                "knots released for the whole horizon of every event; piecewise-linear "
                "between knots"
            ),
            "hidden": "never released; shared preparation across events",
        },
        "initialization": "common_hidden_preparation",
        "preparation_contract": preparation_text(system, tier, naming),
        "clock": {"knots": KNOTS, "end": float(run.time[-1]), "unit": system.time_unit},
        "training_events": [
            {
                **e.as_json(),
                "observed_start": {
                    names[k]: float(run.outputs[k][run.column(e.event_id)][0])
                    for k in tier_outputs(system, tier)
                },
            }
            for e in manifest
            if e.split == "train"
        ],
        "formal_reading": reading,
        "not_certified_by_predicates": NOT_CERTIFIED[system.key],
        "observation_law": {
            "clean": {"percent": 0, "post_start_errors": "none"},
            "noise_percent_levels": [1, 5, 10],
            "target_sd_clean_training": {
                names[k]: sd[k] for k in tier_outputs(system, tier)
            },
            "masks": {
                "stride_2": len(range(0, KNOTS, 2)),
                "stride_4": len(range(0, KNOTS, 4)),
                "start_and_end_kept": True,
            },
        },
        "commitments": {
            "train_payload_sha256": content_sha256(split.model_dump(mode="json")),
            "train_fingerprint": split.fingerprint,
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "generator_source_sha256": source_identity(),
        },
        "public_prompt": text,
    }


def write_example(
    root: Path,
    system: System,
    observation: dict,
    law: str = "canonical",
    naming: str = "named",
    tier: str = "hard",
) -> dict:
    """Write one sealed public/private presentation; a changed resume is refused.

    ``observation`` is the clean observation law from the shared measurement code.
    """
    manifest = events(system)
    run = integrate(system, law, manifest)
    public, private = root / "public", root / "private"
    train = public_split(system, run, manifest, "train", tier, naming)
    val = public_split(system, run, manifest, "validation", tier, naming)
    test_rows = public_rows(
        system, run, [e for e in manifest if e.split == "test"], tier, naming
    )
    if observation.get("percent") != 0:
        raise ValueError("the example is the clean condition")
    with _lock(root):
        seal(public / "specification.json", specification(system, law, naming, tier))
        seal(public / "train.json", train.model_dump(mode="json"))
        seal(public / "val.json", val.model_dump(mode="json"))
        seal(public / "task.json", formal_reading(system, naming, tier))
        seal(public / "observation.json", observation)
        text = prompt(system, naming, tier)
        path = public / "proposer_prompt.txt"
        if path.exists() and path.read_text() != text:
            raise ValueError(f"published prompt differs: {path}")
        path.write_text(text)
        seal(
            private / "key.json", private_key(system, law, naming, tier, run, manifest)
        )
        seal(private / "test.json", {"name": "test", "rows": test_rows})
        receipt = {
            "public": {p.name: file_sha256(p) for p in sorted(public.iterdir())},
            "private": {
                p.name: file_sha256(p)
                for p in sorted(private.iterdir())
                if p.name != "receipt.json"
            },
        }
        seal(private / "receipt.json", receipt)
    return receipt
