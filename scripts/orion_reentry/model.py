"""Generic training, verification and input-only simulation for a single clock edit."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation import plateau
from scripts.graph_release import locks, release
from scripts.orion_continuation import change
from scripts.orion_feedback.data import Event, event, normalize, prepare, start_evidence
from scripts.orion_feedback.model import _seal
from scripts.orion_grouped import cold
from scripts.orion_grouped.panel import _record, _stage
from scripts.orion_selection.phase import _oriented

from . import clock, review


def identity():
    """Freeze numerical scope, independently of panel reporting."""
    sources = [
        Path(__file__),
        Path(clock.__file__),
        Path(review.__file__),
        Path(change.__file__),
        Path(__file__).with_name("__init__.py"),
        Path(cold.__file__),
    ]
    return {
        "cold": cold.identity(),
        "modules": {p.name: content_hash(p.read_text()) for p in sources},
    }


def _parents(root, rows, mode, prior, create):
    if prior is not None:
        family, path = prior
        if family not in cold.KINDS:
            raise ValueError("Unknown learned family")
        cold.separate(root, [path])
        choices = {family: cold.read(path, rows, family)}
    else:
        choices = {}
        for family, route in cold.KINDS.items():
            path = root / "base" / family
            if create:
                if mode == "segment":
                    plateau.solve(path, route, rows)
                else:
                    clock.FAMILIES[family].comparison(rows, checkpoint=path)
            choices[family] = cold.read(path, rows, family)
    qualified = {
        k: a["model"] for k, a in choices.items() if "failure" not in a["model"]
    }
    receipts = {k: a["receipt"] for k, a in choices.items()}
    if not qualified:
        return receipts, None, None
    family = min(
        qualified, key=lambda k: (qualified[k]["optimizer"]["selection"]["risk"], k)
    )
    return receipts, family, qualified[family]


def _export(base, family, trial, slot):
    edited = slot == "edit"
    box = clock.bounds(family)
    point = trial["optimizer"]["point"]
    if not edited:
        if point[-1] != 0:
            raise ValueError("Gain in unchanged control")
        del box[clock.GAIN]
        point = point[:-1]
    return _seal(
        {
            "protocol": review.POLICY["version"],
            "family": family,
            "slot": slot,
            "parent": base["artifact_sha256"],
            "scientific_assessment": "unresolved",
            "equations": clock.equations(family, edited),
            "parameters": dict(zip(box, point, strict=True)),
            "bounds": box,
            "training_nmse": trial["audit"]["nmse"],
            "converged": base["converged"]
            if slot == "original"
            else trial["optimizer"]["converged"],
            **{
                k: base[k]
                for k in ("input", "target", "scales", "orientation", "structure")
            },
        }
    )


def _compare(text, rows, checkpoint, prior, create):
    scope, _ = cold.scope(text, rows)
    root = Path(checkpoint)
    code = identity()
    config = {
        "policy": review.POLICY,
        "public": content_hash([text, rows]),
        "scope": scope.get("mode"),
        "prior": prior[0] if prior else None,
    }
    pin = (
        locks.pin(root, config, code) if create else cold.check_plan(root, config, code)
    )

    def finish(**result):
        if code != identity():
            raise ValueError("Estimator changed during comparison")
        return _record(
            root / "decision.json",
            {
                "plan": pin,
                "scientific_assessment": "unresolved",
                "training_only": True,
                **result,
            },
            create,
        )

    if "excluded" in scope:
        return finish(abstain=scope["excluded"])
    receipts, family, parent = _parents(root, rows, scope["mode"], prior, create)
    if parent is None:
        return finish(abstain="No qualified original", receipts=receipts)
    change.verify(parent, family)
    src, target, scales, raw = prepare(rows)
    data, signs = _oriented(raw)
    starts = start_evidence(data)
    if (src, target, scales, signs, starts) != (
        parent["input"],
        parent["target"],
        parent["scales"],
        parent["orientation"],
        parent["structure"]["contrast"],
    ):
        raise ValueError("Wrong units, roles or preparation")
    point = np.asarray(
        [parent["parameters"][k] for k in clock.LOOPS[family].NAMES] + [0.0]
    )
    judge = None
    trials = {}
    seals = {}
    for slot in review.ARMS[:3]:

        def run(arm=slot):
            nonlocal judge
            if judge is None:
                judge = review.Compare(data, family, starts["decay"])
            return judge.attempt(point, arm)

        key = content_hash([pin, receipts, slot])
        trials[slot] = _stage(root, slot, key, run, create)
        seals[slot] = sealed_read(root / (slot + ".json"))["artifact_sha256"]
    common = {"family": family, "receipts": receipts, "trials": trials, "seals": seals}
    if "failure" in trials["original"]:
        return finish(abstain="Original failed independent checks", **common)
    if abs(trials["original"]["audit"]["nmse"] - parent["training_nmse"]) > 1e-8:
        raise ValueError("Original trajectory discrepancy")
    picked = review.select(trials)
    models = {
        k: _export(parent, family, t, k)
        for k, t in trials.items()
        if "failure" not in t
    }
    return finish(**common, **picked, models=models)


def fit(text: str, rows: list[dict], *, checkpoint: Path, prior=None) -> dict:
    """Fit or resume. Optional prior is (family, authenticated fit directory)."""
    with _lock(Path(checkpoint)):
        return _compare(text, rows, checkpoint, prior, True)


def verify(text: str, rows: list[dict], *, checkpoint: Path, prior=None) -> dict:
    """Reconstruct a decision from verified records without solving or writing."""
    return _compare(text, rows, checkpoint, prior, False)


def selected(decision: dict, arm="automatic") -> dict:
    if not release._verified(decision) or "abstain" in decision:
        raise ValueError("Unavailable decision or scientific scope")
    slot = decision["slots"][arm]
    if slot is None:
        raise ValueError(decision["trials"][arm]["failure"])
    return decision["models"][slot]


def coordinates(model, request):
    """Validate all active model fields and return normalized request coordinates."""
    if not release._verified(model) or model["protocol"] != review.POLICY["version"]:
        raise ValueError("Unverified release")
    family = model["family"]
    edited = model["slot"] == "edit"
    if family not in cold.KINDS or model["slot"] not in review.ARMS[:3]:
        raise ValueError("Unsupported response model")
    bounds = clock.bounds(family)
    if not edited:
        del bounds[clock.GAIN]
    if (
        model["equations"] != clock.equations(family, edited)
        or model["bounds"] != locks.plain(bounds)
        or model["scientific_assessment"] != "unresolved"
        or set(model["parameters"]) != set(bounds)
    ):
        raise ValueError("Unexpected constraints or equation")
    p = []
    for name, (low, high) in bounds.items():
        z = model["parameters"][name]
        if type(z) not in (int, float) or not low <= z <= high:
            raise ValueError("Coefficient out of bounds")
        p.append(z)
    if not edited:
        p.append(0.0)
    raw = event(request, model["input"], model["target"], training=False)
    s = model["scales"]
    a, b = model["orientation"]
    if (
        a not in (-1, 1)
        or b not in (-1, 1)
        or min(s["time"], s["input"], s["output"]) <= 0
        or not all(np.isfinite(v) for v in s.values())
    ):
        raise ValueError("Invalid orientation or units")
    e = normalize(s, raw)
    return Event(e.t, e.u * a, e.y * b), p


def predict(model: dict, request: dict) -> dict[str, list[float]]:
    """Forecast from an exported graph or the complete decision."""
    if "plan" in model:
        model = selected(model)
    e, p = coordinates(model, request)
    y, _ = clock.checked(e, p, model["family"])
    s = model["scales"]
    values = s["output_origin"] + model["orientation"][1] * s["output"] * y
    if not np.isfinite(values).all():
        raise ValueError("Unresolved forecast")
    name = model["target"]
    return {name: [request["initial"][name], *values[1:].tolist()]}
