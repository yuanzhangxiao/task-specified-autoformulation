"""Run all three scientific tests on one fully specified two-state system.

The equations and specification are synthetic. No archive, fitting, model
service or benchmark prompt is required. This is an executable interface
example, not a source of candidates or a translation of a public task.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from autoformalism.research.formal_task import Task
from scripts.feedback_paths import fit, graph, integrate, public

from . import pipeline


def task():
    return public.Brief(
        "Illustrative controlled step. Use the supplied formal specification.",
        Task.model_validate(
            {
                "channels": [
                    {
                        "name": "stimulus",
                        "role": "external_inputs",
                        "unit": "",
                        "use": "required",
                    },
                    {"name": "response", "role": "targets", "unit": ""},
                ],
                "initialization": "common_hidden_preparation",
                "mechanisms": [
                    {"source": "stimulus", "target": "response", "kind": "path"}
                ],
                "target_access": "initial_only",
                "parameters": "shared",
                "interpolation": "piecewise_linear",
                "observation_error": "unspecified",
                "supplied_histories": "inputs_and_auxiliaries",
            }
        ),
    )


def fitted(brief):
    """From zero, the exact unit-step response is y(t)=t exp(-t)."""
    t = np.linspace(0, 6, 121)
    # Include the no-input preparation. The activity check uses observed variation.
    events = [
        {
            "trajectory_id": f"train_{u}",
            "time": t.tolist(),
            "inputs": {"stimulus": np.full_like(t, u).tolist()},
            "targets": {"response": (u * t * np.exp(-t)).tolist()},
            "covariates": {},
            "auxiliaries": {},
        }
        for u in (0, 1)
    ]
    model = graph.Model(
        ("zero",),
        tuple(
            graph.Flow((tip,), "level", (factor,))
            for tip, factor in [
                ("+y1", "u1"),
                ("-y1", "y1"),
                ("+y1", "z1"),
                ("-z1", "u1"),
                ("-z1", "z1"),
            ]
        ),
    )
    data = integrate.Data.prepare(brief, events)
    # The deployed equations use normalized y, z and elapsed time.
    scale = data.info["scale"]
    drive = scale["stimulus"] / scale["response"]
    coef = data.info["duration"] * np.array([drive, 1, 1, drive, 1])
    field = integrate.Field.build(brief, model)
    curve, check = fit.check(field, data.mesh, coef)
    if check["issues"]:
        raise ValueError(check["issues"])
    error = (curve[:1] - data.reference) * data.mesh.weight[:, None]
    loss = float(np.mean(error**2))
    if loss > 1e-12:
        raise ArithmeticError("Analytic solution and simulated response disagree")
    record = {
        "result": {**check, "theta": coef.tolist(), "loss": loss},
        "option": {"model": asdict(model)},
    }
    return events, {"step": record}


def supplied(brief, exclusive: bool):
    """The caller supplies the formal properties directly in this example."""
    scope = {
        "formal": [list(c) for c in brief.clauses()],
        "inputs": list(brief.required),
        "issues": [],
        "coverage": {"cited_all_bullets": True, "unbound": []},
        "checks": [],
        "readings": [],
    }
    for property_name in (
        "negative_relay",
        "opposition",
        "higher_level",
        "exclusive_relay",
    ):
        binding = exclusive or property_name != "exclusive_relay"
        item = {
            "role": "required" if binding else "optional",
            "kind": property_name,
            "source": "u1",
            "target": "y1",
            "citation": "illustration",
        }
        scope["readings"].append(item)
        if binding:
            scope["checks"].append(item)
    return scope


def demo():
    b = task()
    rows, fits = fitted(b)
    out = {}
    for exclusive in [False, True]:
        result = pipeline.assess_pool(b, rows, supplied(b, exclusive), fits)
        info = result["models"]["step"]
        out["exclusive" if exclusive else "additional_paths_allowed"] = {
            "forecast": result["selection"]["primary"],
            "checks": {
                r["kind"]: {k: r.get(k) for k in ("role", "status", "basis", "veto")}
                for r in [*info["obligations"], *info["optional"]]
            },
        }
    return out


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
