"""A reusable training-only, conditional expansion of the bounded cycle."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_cycles import model as cycle
from scripts.orion_feedback.data import Event, event, normalize, prepare, start_evidence
from scripts.orion_feedback.model import _seal
from scripts.orion_selection import phase

from . import dynamics, search

VERSION = "causal-memory-revision-1"
POLICY = {
    "version": VERSION,
    "starts": search.STARTS,
    "branches": search.BRANCHES,
    "cap": search.CAP,
    "routes": ["parent", "continued", "automatic", "edit_only"],
    "criterion": "Fit-only waveform support, training risk and response preservation",
    "scope": "Signed command and signed output with shared hidden preparation and "
    "sustained turns. No per-event switching or latent identification claim.",
}


def identity():
    """Code identity also includes the parent fitting pipeline."""
    return cycle.identity() | {
        "memory/" + p.name: content_hash(p.read_text())
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }


def _parent(root: Path, rows, code):
    """Verify all old fitting stages read-only. Never consult old forecast files."""
    plan = sealed_read(root / "plan.json")
    cfg = {"training": content_hash(rows), "policy": cycle.POLICY}
    expected = locks.plain(
        {
            "config": cfg,
            "code": code,
            "runtime": _runtime(),
            "source": _source_identity(),
            "training_only": True,
        }
    )
    if plan["artifact_sha256"] != content_hash(expected):
        raise ValueError("Incompatible parent code, environment or fitting rows")
    record = sealed_read(root / "comparison.json")
    result = record["value"]
    if (
        record["plan"] != plan["artifact_sha256"]
        or result["training"] != cfg["training"]
    ):
        raise ValueError("Parent comparison identity differs")
    cycle.verify_history(root, result)
    return result


def _export(parent, result, route):
    key = result["routes"][route]
    if key is None:
        return {"failure": "No numerically qualified additional memory"}
    if key == "v4":
        return parent
    row = next(q for q in result["history"] if q["slot"] == key)
    edge = row["edge"]
    names = dynamics.NAMES if edge else cycle.NAMES
    info = {k: v for k, v in parent.items() if k != "artifact_sha256"}
    info.update(
        {
            "route": route,
            "optimizer": {
                k: v for k, v in row.items() if k not in ("point", "initial", "audit")
            },
            "parameters": dict(zip(names, row["point"], strict=True)),
            "training_nmse": row["audit"]["training_nmse"],
            "audit": row["audit"],
            "converged": row["converged"],
            "work": {**parent["work"], "additional_evaluations": result["evaluations"]},
            "origin": parent["artifact_sha256"],
        }
    )
    if edge:
        src, site = dynamics.split(edge)
        info.update(
            {
                "protocol": VERSION,
                "edge": edge,
                "family": "bounded cycle with one serial lag",
                "equations": dynamics.equations(edge),
                "structure": {
                    **parent["structure"],
                    "h": f"Shared causal lag of {src} acting on {site} in scaled units",
                },
                "constraints": {
                    **parent["constraints"],
                    "bounds": dynamics.BOX,
                    "lag": "h starts at zero and tracks d inside their convex hull. "
                    "A positive clock preserves the planar repeller. "
                    "Both memory states and the output add stable directions.",
                    "loop": "Constant drive gives one repeller in the limiting "
                    "activation and follower plane.",
                },
                "complexity": {
                    "states": 5,
                    "latent": 4,
                    "estimated": len(names),
                    "joint_fit": len(row["fitted"]),
                },
            }
        )
    return _seal(info)


def _verify(root, record, pin, old):
    if record["plan"] != pin:
        raise ValueError("Changed memory study plan")
    result = record["value"]
    if result["parent"] != content_hash(old) or result["training"] != old["training"]:
        raise ValueError("Changed memory fit inputs")
    for label, seal in result["seals"].items():
        saved = sealed_read(root / (label + ".json"))
        if saved["artifact_sha256"] != seal or saved["plan"] != content_hash(
            [pin, label]
        ):
            raise ValueError("Modified screening or fitting stage")
    if result["models"] != {
        r: _export(old["models"]["stable"], result, r) for r in POLICY["routes"]
    }:
        raise ValueError("Invalid memory export")


def comparison(
    rows: list[dict], *, checkpoint: Path, parent_checkpoint: Path | None = None
) -> dict:
    """Fit on these events. The optional prior must use exactly these rows."""
    src, target, scales, raw = prepare(rows)
    data, signs = phase._oriented(raw)
    turns = [phase._turns(e.y) for e in data if np.ptp(e.u) == 0]
    if max(turns, default=0) < 3:
        raise ValueError("Need sustained oscillation evidence at constant command")
    evidence = start_evidence(data)
    root = Path(checkpoint)
    if parent_checkpoint is not None and (
        root.resolve().is_relative_to(Path(parent_checkpoint).resolve())
        or Path(parent_checkpoint).resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Use a separate memory checkpoint")
    with _lock(root):
        code = identity()
        if parent_checkpoint is None:
            old = cycle.comparison(rows, checkpoint=root / "baseline")
        else:
            old = _parent(Path(parent_checkpoint), rows, cycle.identity())
        primary = old["models"]["stable"]
        if "failure" in primary:
            raise ValueError(primary["failure"])
        if primary != cycle._export(
            old, "stable", src, target, scales, signs, turns, evidence
        ):
            raise ValueError("Original fitting export differs")
        config = {
            "training": content_hash(rows),
            "parent": content_hash(old),
            "policy": POLICY,
        }
        pin = locks.pin(root, config, code)

        def build():
            seals = {}

            def stage(label, fn):
                value = locks.stage(root, label, content_hash([pin, label]), fn)
                seals[label] = sealed_read(root / (label + ".json"))["artifact_sha256"]
                return value

            result = search.choose(data, old, evidence["decay"], stage)
            return {
                **result,
                **config,
                "seals": seals,
                "models": {r: _export(primary, result, r) for r in POLICY["routes"]},
            }

        result = locks.stage(root, "comparison", pin, build)
        _verify(root, sealed_read(root / "comparison.json"), pin, old)
        if identity() != code:
            raise ValueError("Implementation changed during fitting")
        return result


def fit(
    rows: list[dict], *, checkpoint: Path, parent_checkpoint: Path | None = None
) -> dict:
    """Single selected ODE. Omit parent_checkpoint to run the parent from scratch."""
    return comparison(rows, checkpoint=checkpoint, parent_checkpoint=parent_checkpoint)[
        "models"
    ]["automatic"]


def predict(model: dict, request: dict) -> dict[str, list[float]]:
    """Predict exactly one supplied input and measured start without future values."""
    if model.get("protocol") == cycle.VERSION:
        return cycle.predict(model, request)
    if model.get("protocol") != VERSION or model.get("artifact_sha256") != content_hash(
        {k: v for k, v in model.items() if k != "artifact_sha256"}
    ):
        raise ValueError("Invalid memory model seal")
    edge = model["edge"]
    if set(model["parameters"]) != set(dynamics.NAMES) or model[
        "equations"
    ] != dynamics.equations(edge):
        raise ValueError("Incomplete or inconsistent memory model")
    p = np.array([model["parameters"][name] for name in dynamics.NAMES])
    a, b = model["orientation"]
    if (
        a not in (-1, 1)
        or b not in (-1, 1)
        or not np.all((p >= dynamics.LOW) & (p <= dynamics.HIGH))
    ):
        raise ValueError("Invalid orientation or parameters")
    scales = model["scales"]
    if (
        not all(np.isfinite(list(scales.values())))
        or min(scales["time"], scales["input"], scales["output"]) <= 0
    ):
        raise ValueError("Invalid scales")
    target = model["target"]
    raw = event(request, model["input"], target, training=False)
    e = normalize(scales, raw)
    curve = dynamics.checked(Event(e.t, a * e.u, b * e.y), p, edge)[0]
    y = scales["output_origin"] + b * scales["output"] * curve
    if not np.all(np.isfinite(y)):
        raise ValueError("Nonfinite prediction")
    return {target: [float(raw.y[0]), *y[1:].tolist()]}


def verify_history(root: Path, result: dict, rows, parent_checkpoint: Path | None):
    """Read-only verification at freeze and scoring. Do not recreate missing fits."""
    previous = root / "baseline" if parent_checkpoint is None else parent_checkpoint
    old = _parent(previous, rows, cycle.identity())
    configuration = {
        "training": content_hash(rows),
        "parent": content_hash(old),
        "policy": POLICY,
    }
    pin = sealed_read(root / "plan.json")
    expected = locks.plain(
        {
            "config": configuration,
            "code": identity(),
            "source": _source_identity(),
            "runtime": _runtime(),
            "training_only": True,
        }
    )
    record = sealed_read(root / "comparison.json")
    if record["value"] != result or pin["artifact_sha256"] != content_hash(expected):
        raise ValueError("Invalid memory fit provenance")
    _verify(root, record, pin["artifact_sha256"], old)
