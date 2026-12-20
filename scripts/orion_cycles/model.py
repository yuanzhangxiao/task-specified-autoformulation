"""Shared bounded feedback with separately fitted readout, clock and tilt."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_feedback.data import Event, event, normalize, prepare, start_evidence
from scripts.orion_feedback.model import _seal
from scripts.orion_selection import phase
from scripts.orion_stability import model as previous

from . import search
from .oscillator import BOX, HIGH, LOW, NAMES, checked

VERSION = "bounded-cycle-1"
POLICY = {
    "eligibility": "One signed command, signed target, common preparation, "
    "at least three prominent alternating extrema under a constant command",
    "routes": ["stable", "loss_only", "direct"],
    "rank": "Complete free training NMSE + mean squared effect of +/-2.5% command "
    "rescaling + squared excess over the training range with 0.5 SD padding "
    "under sustained commands at both extremes of normalized magnitude.",
    "scope": "These diagnostics do not confer unique mechanistic identification.",
}


def identity():
    """Bind the source files of the original numerical helpers and this study."""
    return (
        previous.identity()
        | locks.revision()
        | {
            "cycles/" + f.name: content_hash(f.read_text())
            for f in sorted(Path(__file__).parent.glob("*.py"))
        }
    )


def equations():
    return {
        "s": "(time-start_time)/scales.time. Dots refer to normalized time.",
        "u": "orientation[0]*(input-scales.input_origin)/scales.input. "
        "Interpolate linearly before applying the nonlinearity.",
        "f": "tanh(input_shape*u)/input_shape",
        "q": "f-m",
        "beta": "1+follower_rate/activation_rate+excess_gain",
        "W": "beta-1+restoring",
        "z": "0.98*sqrt(excess_gain/beta)*tanh(tilt+tilt_gain*m)",
        "C": "atanh(z)-(1-restoring)*z",
        "speed": "1+speed_gain*(input_shape*m)^2",
        "drive": "C+beta*x-W*v+(fast_gain+fast_modulation*m)*q",
        "dm/ds": "memory_rate*q",
        "dx/ds": "activation_rate*speed*(tanh(drive)-x)",
        "dv/ds": "follower_rate*speed*(x-v)+"
        "(follower_gain+follower_modulation*m)*q*(1-v^2)",
        "dy/ds": "bias+amplitude*tanh(activation_scale*x+threshold_shift+"
        "memory_read*m+follower_read*v)-output_rate*y",
        "initial": "m=0, x=activation0, v=follower0, "
        "y=orientation[1]*(measured_start-scales.output_origin)/scales.output",
        "observation": "scales.output_origin + orientation[1]*scales.output*y",
    }


def _export(result, route, src, target, scales, signs, turns, evidence):
    key = result["routes"][route]
    if key is None:
        return {"failure": "No qualified autonomous endpoint", "route": route}
    trial = next(r for r in result["history"] if r["slot"] == key)
    if trial["strength"] or trial["horizon"] != 1.0 or trial["source_weight"]:
        raise ValueError("Expected a free complete simulation")
    audit = result["audits"][key]
    return _seal(
        {
            "protocol": VERSION,
            "input": src,
            "target": target,
            "route": route,
            "family": "bounded excitation, delayed inhibition and even speed",
            "parameters": dict(zip(NAMES, trial["point"], strict=True)),
            "equations": equations(),
            "scales": scales,
            "orientation": signs,
            "training_nmse": audit["training_nmse"],
            "optimizer": {k: v for k, v in trial.items() if k != "point"},
            "converged": trial["converged"]
            and len(trial["fitted"]) == len(NAMES) - int(evidence["decay"] is not None),
            "audit": audit,
            "structure": {
                "m": "Leaky command memory, scaled command units",
                "x": "Activation with self-limiting feedback, relative units",
                "v": "Lagged inhibitor tracking signed activation, relative units",
                "y": "Signed readout with bounded production, centered SD units",
                "contrast": evidence,
                "constant_command_turns": turns,
                "initialization": "One shared preparation plus measured output start.",
            },
            "constraints": {
                "bounds": BOX,
                "domain": "Signed states. Positive rates. "
                "|input_shape*m|, |x| and |v| are at most one.",
                "loop": "A constant input gives a unique repelling equilibrium in the "
                "limiting activation and follower plane. The full four-state "
                "equilibrium has stable memory and output directions.",
                "qualification": "Finite training pathways and mesh checks only.",
            },
            "complexity": {
                "states": 4,
                "latent": 3,
                "estimated": len(NAMES),
                "joint_fit": len(NAMES) - int(evidence["decay"] is not None),
            },
            "work": {"campaign_evaluations": result["evaluations"]},
        }
    )


def verify_history(root, result):
    """Verify starts against the sealed history, even after a completed resume."""
    pin = sealed_read(root / "plan.json")["artifact_sha256"]
    for report in result["history"]:
        record = sealed_read(root / (report["slot"] + ".json"))
        if (
            record["plan"] != content_hash([pin, report["slot"]])
            or record["artifact_sha256"] != result["seals"][report["slot"]]
            or any(report.get(k) != v for k, v in record["value"].items())
        ):
            raise ValueError("Optimizer history differs")


def comparison(rows: list[dict], *, checkpoint: Path) -> dict:
    """Run all prespecified paths on the supplied fitting set, or resume them."""
    src, target, scales, raw = prepare(rows)
    data, signs = phase._oriented(raw)
    turns = [phase._turns(e.y) for e in data if np.ptp(e.u) == 0]
    if max(turns, default=0) < 3:
        raise ValueError("Need sustained oscillation evidence at constant command")
    evidence = start_evidence(data)
    root = Path(checkpoint)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"training": content_hash(rows), "policy": POLICY}, code)

        def build():
            result = search.choose(
                data,
                evidence["decay"],
                lambda k, fn: locks.stage(root, k, content_hash([pin, k]), fn),
            )
            models = {
                a: _export(result, a, src, target, scales, signs, turns, evidence)
                for a in POLICY["routes"]
            }
            return {
                **result,
                "models": models,
                "training": content_hash(rows),
                "seals": {
                    r["slot"]: sealed_read(root / (r["slot"] + ".json"))[
                        "artifact_sha256"
                    ]
                    for r in result["history"]
                },
            }

        result = locks.stage(root, "comparison", pin, build)
        verify_history(root, result)
        if code != identity() or result["training"] != content_hash(rows):
            raise ValueError("Changing fit identity")
        return result


def fit(rows: list[dict], *, checkpoint: Path) -> dict:
    """Return one sealed ODE, never a per-request mixture."""
    item = comparison(rows, checkpoint=checkpoint)["models"]["stable"]
    if "failure" in item:
        raise ValueError(item["failure"])
    return item


def predict(model: dict, request: dict) -> dict[str, list[float]]:
    """No future outputs, assimilation, per-event parameters or switching."""
    if model.get("protocol") != VERSION or model.get("artifact_sha256") != content_hash(
        {k: v for k, v in model.items() if k != "artifact_sha256"}
    ):
        raise ValueError("Invalid response model seal")
    if set(model["parameters"]) != set(NAMES):
        raise ValueError("Incomplete parameter list")
    point = [model["parameters"][k] for k in NAMES]
    a, b = model["orientation"]
    if (
        a not in (-1, 1)
        or b not in (-1, 1)
        or not np.all((point >= LOW) & (point <= HIGH))
        or model["equations"] != equations()
    ):
        raise ValueError("Out-of-domain model")
    src = model["input"]
    target = model["target"]
    s = model["scales"]
    if (
        not all(np.isfinite(list(s.values())))
        or min(s["time"], s["input"], s["output"]) <= 0
    ):
        raise ValueError("Invalid scales")
    raw = event(request, src, target, training=False)
    z = normalize(s, raw)
    pred, _ = checked(Event(z.t, z.u * a, z.y * b), point)
    curve = s["output_origin"] + b * s["output"] * pred
    if not np.isfinite(curve).all():
        raise ValueError("Nonfinite curve")
    return {target: [float(raw.y[0]), *curve[1:].tolist()]}
