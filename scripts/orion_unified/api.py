"""Portable numerical records for explicit attempts in a restored policy bundle."""

from __future__ import annotations

from functools import cache
from math import isclose
from pathlib import Path

from autoformalism.fitting.public_fitting import _runtime, _source_identity
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import pipeline
from scripts.closed_response import dynamics
from scripts.forecast_all import graph as recovery
from scripts.forecast_all import issue, reference
from scripts.graph_choice import policy
from scripts.graph_release import frozen, guard_replay, locks, release
from scripts.orion_cycles import model as cycle
from scripts.orion_stability import model as oscillator
from scripts.shape_response import menu, revision

from . import balance, controlled, integrated, oscillators, payload, special

VERSION = "orion-unified-numerical-1"
LEGACY = {"original", *payload.REVISIONS, *payload.RECOVERED}
DESCRIPTION = {
    "equations",
    "parameters",
    "initials",
    "dependencies",
    "graph_scope",
    "limitations",
}
DOMAINS = {"unassessed", "unspecified", "unrestricted", "positive", "nonnegative"}
ERRORS = guard_replay.FAILURES


def identity() -> dict:
    """Fresh implementation signature for the outer study's start/end checks."""
    pkg = Path(__file__).parent
    paths = [pkg / "__init__.py", Path(__file__)]
    paths.extend(
        Path(m.__file__)
        for m in (balance, controlled, integrated, oscillators, payload, special)
    )
    return {
        "protocol": VERSION,
        "files": {p.name: content_hash(p.read_text()) for p in paths},
        "choice": content_hash(policy.identity()),
        "source": _source_identity(),
        "runtime": _runtime(),
    }


@cache
def _loaded() -> str:
    """Process-local compatibility check. Outer experiments pin fresh identities."""
    return content_hash(identity())


def _describe(method: str, model: dict, layout: dict) -> dict:
    if method == "original" and model["engine"] in controlled.ENGINES:
        return controlled.describe(model, layout)
    if method in LEGACY:
        return integrated.describe(method, model, layout)
    if method in ("compact", "protected_response"):
        return special.describe(method, model)
    if method in ("balance", "response_reference"):
        return balance.describe(method, model)
    if method in ("oscillator", "cycle", "feedback"):
        return oscillators.describe(method, model)
    if method == "persistence" and model == {"targets": layout["initial"]}:
        return {
            "equations": dict.fromkeys(model["targets"], "zero derivative"),
            "parameters": {},
            "initials": dict.fromkeys(model["targets"], "measured_start"),
            "dependencies": {n: [] for n in model["targets"]},
            "graph_scope": "structural",
            "limitations": ["Persistence baseline only. No dynamical coupling."],
        }
    raise ValueError("Unknown forecast method")


def _schema(layout: dict, domains: dict, info: dict) -> None:
    if (
        set(layout) != {"initial", "inputs", "auxiliaries", "covariates"}
        or not layout["initial"]
        or set(domains) != set(layout["initial"])
        or not set(domains.values()) <= DOMAINS
        or set(info) != DESCRIPTION
        or info["graph_scope"] not in {"conservative", "structural", "limited"}
    ):
        raise ValueError("Inconsistent roles, graph scope or output domains")
    names = [n for group in layout.values() for n in group]
    if len(set(names)) != len(names) or any(
        not isinstance(n, str) or not n or n.startswith("@") for n in names
    ):
        raise ValueError("Ambiguous public symbols")
    edges = info["dependencies"]
    if not set(layout["initial"]) <= edges.keys():
        raise ValueError("Missing named output")
    allowed = set(names) | edges.keys() | {"t"}
    for key, inputs in edges.items():
        if (
            (key not in layout["initial"] and not key.startswith("@"))
            or not isinstance(inputs, list)
            or not set(inputs) <= allowed
            or len(set(inputs)) != len(inputs)
        ):
            raise ValueError(f"Unknown or ambiguous dependencies for {key}")


def _starts(method: str, model: dict, layout: dict) -> list[str]:
    """Algebraic targets can be generated at t0 instead of being imposed."""
    if method not in LEGACY or (
        method == "original" and model["engine"] in controlled.ENGINES
    ):
        return layout["initial"]
    rules = integrated.extract(method, model)["spec"]["graph"]["initializers"]
    return [
        y
        for y in layout["initial"]
        if rules.get(y, {}).get("channel") == y
        and rules[y]["mode"] == "observed_initial"
    ]


def export(bundle: tuple, method: str) -> dict:
    """Resolve an available method from policy.restore with no new fitting."""
    try:
        base, _, selection = payload.checked(bundle)
        fit = base["ctx"]["fit"]
        layout = fit["layout"]
        declared = fit["channel_scope"]["domains"]
        if not set(declared) <= set(layout["initial"]):
            raise ValueError("Unknown domain declaration")
        domains = {y: declared.get(y, "unassessed") for y in layout["initial"]}
        model = payload.get(bundle, method)
        info = _describe(method, model, layout)
        _schema(layout, domains, info)
        origin = {
            "public": fit["public"],
            "choice": selection["artifact_sha256"],
            "panel": selection["parent"],
            "recommendation": fit["artifact_sha256"],
            "original_route": fit["original_route"],
            "original_action": fit["original_action"],
            "scientific_report": fit["scientific_report"],
            "nominal_order": base["decision"]["order"],
        }
        record = locks.plain(
            {
                "protocol": VERSION,
                "implementation": _loaded(),
                "method": method,
                "origin": origin,
                "numerical_only": True,
                "layout": layout,
                "domains": domains,
                "model": model,
                "measured_starts": _starts(method, model, layout),
                **info,
            }
        )
        return record | {"artifact_sha256": content_hash(record)}
    except ERRORS as exc:
        raise ValueError(f"Cannot export {method!r}: {exc}") from exc


def _check(record: dict) -> None:
    try:
        if (
            not isinstance(record, dict)
            or not release._verified(record)
            or record["protocol"] != VERSION
            or record["implementation"] != _loaded()
            or record["numerical_only"] is not True
        ):
            raise ValueError("Unverified or incompatible numerical export")
        _schema(
            record["layout"], record["domains"], {k: record[k] for k in DESCRIPTION}
        )
    except ERRORS as exc:
        raise ValueError(f"Invalid numerical record: {exc}") from exc


def graph(record: dict) -> dict[str, list[str]]:
    """Return detached direct dynamical or algebraic sources by destination."""
    _check(record)
    return {k: list(v) for k, v in record["dependencies"].items()}


def _run(method: str, m: dict, e: dict) -> dict:
    if method == "original":
        return frozen.predict(m, [e])[0]
    if method in payload.REVISIONS:
        y, _ = issue._challenger({"model": m["candidate"]}, e)
        if method == "protected_revision":
            parent = frozen.predict(m["parent"], [e])[0]
            if any(y[k] != parent[k] for k in parent if k != m["target"]):
                raise ValueError("Output preservation unverified")
        return y
    if method in payload.RECOVERED:
        y, diagnostics = recovery.predict(m, e)
        if diagnostics["warnings"]:
            raise ValueError(", ".join(diagnostics["warnings"]))
        return y
    if method == "compact":
        return dynamics.simulate(m, [e])[0]
    if method == "protected_response":
        a, d = m["affine"], m["driver"]
        neutral = revision.affine.batch(a, [e], neutral=d)
        return menu.response(a, d, m["solution"], [e], neutral, factor=4)[0]
    if method == "cycle":
        return cycle.predict(m, e)
    if method == "oscillator":
        return oscillator.predict(m, e)
    if method in ("balance", "feedback"):
        return pipeline.predict(m, [e])[0]
    if method == "response_reference":
        return reference.predict(m, e)
    if method == "persistence":
        return {y: [v] * len(e["time"]) for y, v in e["initial"].items()}
    raise ValueError("Unknown numerical method")


def _one(record: dict, request: dict) -> dict:
    """Reject invalid on-grid results without clipping, substitution or refitting."""
    issue.validate(record["layout"], request)
    for y, domain in record["domains"].items():
        guard_replay.validate([request["initial"][y]], domain)
    item = issue._attempt(
        lambda: (_run(record["method"], record["model"], request), {}),
        request,
        record["domains"],
    )
    if item["status"] != "forecast":
        raise ValueError(item["reason"])
    if item["warnings"]:
        raise ValueError(", ".join(item["warnings"]))
    curve = item["predicted"]
    for y in record["measured_starts"]:
        if not isclose(
            curve[y][0], request["initial"][y], rel_tol=2.0e-14, abs_tol=1.0e-14
        ):
            raise ValueError(f"Changed measured start for {y}")
    return curve


def predict(record: dict, requests: list[dict]) -> list[dict[str, list[float]]]:
    """Replay in request order, independently. No fallback or partial result."""
    _check(record)
    if not isinstance(requests, list) or not requests:
        raise ValueError("Provide a nonempty list of input-only requests")
    curves = []
    for i, req in enumerate(requests):
        try:
            curves.append(_one(record, req))
        except ERRORS as exc:
            raise ValueError(f"{record['method']} request {i}: {exc}") from exc
    return curves
