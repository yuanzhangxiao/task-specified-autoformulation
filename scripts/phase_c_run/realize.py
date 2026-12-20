"""Replay additions to the numerical export without relying on a directory.

Derive dependencies from the trusted mathematical kernels with the fitted
constants substituted. Text printed for an equation is never executable.
"""

from __future__ import annotations

from functools import cache
from math import isclose
from pathlib import Path

from autoformalism.staged_topology import content_hash
from scripts.forecast_all import issue
from scripts.graph_family import edits, feedback
from scripts.graph_family import predict as family
from scripts.graph_gains import flow, revision
from scripts.graph_release import guard_replay, locks, release
from scripts.orion_unified import api, special

from . import widen

GAIN = "protected_gain"
LOOP = "expanded_feedback"
VERSION = "training-revisions-1"


def identity() -> dict:
    return {
        "version": VERSION,
        "exports": api.identity(),
        "expansion": widen.identity(),
        "gain": revision.identity(),
        "file": content_hash(Path(__file__).read_text()),
    }


@cache
def _loaded() -> str:
    """The outer stage checks the fresh source signature before publishing."""
    return content_hash(identity())


def _gain(payload: dict) -> dict:
    parent, trial = payload["model"], payload["trial"]
    system = flow.InputGraph(parent, trial["driver"], trial["lag"])
    g, p = system.g, trial["point"]
    if (
        system.description(p) != trial["model"]
        or system.check(payload["contract"], p) != trial["evidence"]["graph"]
    ):
        raise ValueError("Gain realization differs from protected fit")
    sys = special._System(g["layout"], g["driver"])
    names = [*g["targets"], "@return", *special._transit(g)]
    if system.lag:
        names.append("@input_lag")
    coords = sys.states(names)
    scales = [*g["units"], *([1.0] * (len(coords) - 2))]
    for j in range(2):
        coords[j] = (coords[j] - g["center"][j]) / scales[j]
    loss = g.get("loss")
    aux = (sys.var[loss["name"]] - loss["origin"]) * loss["weight"] if loss else 0.0
    external = [(sys.var[d["name"]] - d["origin"]) / d["scale"] for d in g["external"]]
    rates = system.equation(coords, [sys.u, aux, *external], p, lib=sys.ca)
    sys.rhs = {
        k: v * r / sys.duration for k, v, r in zip(names, scales, rates, strict=True)
    }
    sys.parameters.update(
        coefficients=dict(zip(system.model_names, system.unpack(p), strict=True)),
        input_revision=trial["model"],
        center=g["center"],
        units=g["units"],
    )
    return sys.describe()


def _loop(payload: dict) -> dict:
    import casadi as ca

    model = payload["baseline"]
    terms, vector = family.unpack(model)
    p = vector.tolist()
    y, u = model["target"], model["input"]
    a, b = model["orientation"]
    s = model["scales"]
    names = ["@m", "@x", "@v", y]
    z = [ca.SX.sym(k) for k in names]
    z[-1] = b * (z[-1] - s["output_origin"]) / s["output"]
    control = a * (ca.SX.sym(u) - s["input_origin"]) / s["input"]
    edge = payload["feedback"]
    if edge:
        if (
            edge["state"] not in feedback.candidates()
            or not abs(edge["gain"]) <= edits.CAP
        ):
            raise ValueError("Unsupported return path")
        rates = feedback.field(z, control, [*p, edge["gain"]], terms, edge["state"], ca)
    else:
        rates = edits.field(z, control, p, terms, ca)
    rates = [r / s["time"] for r in rates]
    rates[-1] *= b * s["output"]
    fields = {k: ca.simplify(r) for k, r in zip(names, rates, strict=True)}
    return {
        "graph_scope": "conservative",
        "dependencies": {
            k: sorted(v.name() for v in ca.symvar(f)) for k, f in fields.items()
        },
        "equations": {
            "derivatives": {k: special._render(ca, f) for k, f in fields.items()},
            "algebraic": {},
        },
        "parameters": {
            "coefficients": model["parameters"],
            "scales": s,
            "orientation": [a, b],
            "return": edge,
        },
        "initials": {"@m": 0.0, "@x": p[10], "@v": p[11], y: "measured_start"},
        "limitations": [
            "Physical time and observed units. Hidden states use scaled coordinates. "
            "Reachability alone does not exclude cancellation."
        ],
    }


def _new(parent: dict, method: str, payload: dict, receipt: str) -> dict:
    api.graph(parent)
    if (method, parent["method"]) not in {(GAIN, "compact"), (LOOP, "cycle")}:
        raise ValueError("Mismatched numerical family")
    info = (_gain if method == GAIN else _loop)(payload)
    api._schema(parent["layout"], parent["domains"], info)
    record = locks.plain(
        {
            "protocol": VERSION,
            "implementation": _loaded(),
            "method": method,
            "model": payload,
            "numerical_only": True,
            "layout": parent["layout"],
            "domains": parent["domains"],
            "measured_starts": parent["measured_starts"],
            "origin": parent["origin"]
            | {"revision": receipt, "before": parent["artifact_sha256"]},
            **info,
        }
    )
    return record | {"artifact_sha256": content_hash(record)}


def gain(parent: dict, fit: dict) -> dict:
    if (
        not release._verified(fit)
        or not fit["choice"]
        or fit["model"] != parent["model"]
        or fit["public"] != parent["origin"]["public"]
        or not fit["training_only"]
    ):
        raise ValueError("Unmatched gain fit")
    trial = fit["attempts"][fit["choice"]]
    return _new(
        parent,
        GAIN,
        {k: fit[k] for k in ("model", "contract")} | {"trial": trial},
        fit["artifact_sha256"],
    )


def loop(parent: dict, expanded: dict) -> dict:
    if not release._verified(expanded) or not expanded["training_only"]:
        raise ValueError("Unmatched expansion")
    original = expanded["alternatives"]["parent"]["model"]["baseline"]
    if any(
        parent["model"][k] != original[k]
        for k in ("input", "target", "orientation", "scales", "parameters")
    ):
        raise ValueError("Wrong expansion parent")
    graph = expanded["alternatives"][expanded["selected"]]["model"]
    return _new(parent, LOOP, graph, expanded["artifact_sha256"])


def graph(record: dict) -> dict:
    """Verify implementation and payload before accepting structural evidence."""
    if record.get("protocol") != VERSION:
        return api.graph(record)
    if (
        not release._verified(record)
        or record["implementation"] != _loaded()
        or record["method"] not in {GAIN, LOOP}
    ):
        raise ValueError("Unverified equation revision")
    return {k: list(v) for k, v in record["dependencies"].items()}


def _one(record: dict, request: dict) -> dict:
    issue.validate(record["layout"], request)
    for y, domain in record["domains"].items():
        guard_replay.validate([request["initial"][y]], domain)
    model = record["model"]
    if record["method"] == GAIN:
        curve = revision.alternative(model, model["trial"], [request])[0]
    else:
        out = feedback.forecast(model, request)
        if "failure" in out or out["review"]:
            raise ValueError("Feedback integration unverified")
        curve = {model["baseline"]["target"]: out["predicted"]}
    item = issue._attempt(lambda: (curve, {}), request, record["domains"])
    if item["status"] != "forecast" or item["warnings"]:
        raise ValueError("Failed domain or numerical replay")
    if any(
        not isclose(curve[k][0], request["initial"][k], rel_tol=2e-14, abs_tol=1e-14)
        for k in record["measured_starts"]
    ):
        raise ValueError("Changed measured initial value")
    return curve


def predict(record: dict, requests: list[dict]) -> list[dict]:
    """Issue only this model. A caller may apply a separate named fallback."""
    if record.get("protocol") != VERSION:
        return api.predict(record, requests)
    graph(record)
    if not isinstance(requests, list) or not requests:
        raise ValueError("Expected a nonempty list of input schedules")
    return [_one(record, r) for r in requests]
