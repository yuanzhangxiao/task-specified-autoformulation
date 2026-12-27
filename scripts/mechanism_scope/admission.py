"""Scientific evidence on fitted equations after deciding which predicates bind."""

from __future__ import annotations

from dataclasses import replace

from scripts.feedback_paths import audit, graph
from scripts.feedback_paths.public import Brief
from scripts.hypothesis_selection import evidence, policy
from scripts.process_evidence import determine, interpret

PATH = {"positive_path", "negative_path"}
RETURN = {"inhibitory_return", "excitatory_return"}


def route(profile: audit.Profile, kind: str, s: str, t: str) -> dict:
    """A sign on the returning leg and a product around the loop are distinct."""
    if kind not in PATH | RETURN or (s == t) != (kind in RETURN):
        raise ValueError("Invalid route test")
    expected = "-" if kind in {"negative_path", "inhibitory_return"} else "+"
    tests = []
    for path in graph.paths(profile.declared, s, t):
        tail = path
        if kind in RETURN:
            start = next(
                (i for i, z in enumerate(path[1:-1], 1) if z in profile.latent), None
            )
            if start is None:
                continue
            tail = path[start:]
        sign = (
            "inactive"
            if evidence.polarity(profile, path) == "inactive"
            else evidence.polarity(profile, tail)
        )
        tests.append({"path": path, "signed_part": tail, "polarity": sign})
    signs = {p["polarity"] for p in tests}
    status = (
        "consistent"
        if expected in signs
        else ("unresolved" if signs & {"mixed", "inactive"} else "conflict")
    )
    return {"status": status, "routes": tests, "expected": expected}


def excluded(profile: audit.Profile, k: str, s: str, t: str) -> bool:
    """Only return true for a structurally absent prerequisite on this graph."""
    if k in {"increases_rate", "decreases_rate"}:
        return (s, t) not in profile.declared
    if k in PATH:
        return not graph.paths(profile.declared, s, t)
    if k in RETURN | interpret.RELAY | {
        "positive_loop",
        "negative_loop",
        "return_loop",
        "exclusive_relay",
    }:
        return not graph.mediation(profile.declared, profile.latent, s, t)["relay"]
    return False


def _positive(profile, claim, prior, readout):
    c = interpret.identity(claim)
    _, s, t, k = c
    if c in prior:
        return prior[c]
    if k in RETURN | PATH:
        return route(profile, k, s, t)
    if k in interpret.RELAY and readout:
        return {"status": "unresolved", "reason": "drive through algebraic readout"}
    if k in {"return_loop", "hidden_relay", "positive_loop", "negative_loop"}:
        return evidence.classify(claim, profile, None, [], set(), [])
    raise ValueError("Unregistered graph predicate")


def test_clause(
    profile: audit.Profile, claim: dict, prior: dict, readout: bool = False
) -> dict:
    """Never invert a missing sufficient witness into proof of a prohibition."""
    test = _positive(profile, claim, prior, readout)
    status = test["status"]
    if claim["role"] == "forbidden":
        _, s, t, k = interpret.identity(claim)
        if status == "consistent":
            status = "conflict"
        elif not readout and excluded(profile, k, s, t):
            status = "consistent"
        else:
            status = "unresolved"
    return {
        **test,
        **claim,
        "status": status,
        "presence": test["status"],
        "veto": bool(test.get("veto") and claim["role"] == "required"),
    }


def formal(b: Brief, profile: audit.Profile) -> dict:
    """Recheck all formal paths and required inputs on the active graph."""
    gaps = graph.missing(b, profile.latent, set(profile.active))
    return {
        "source": "*",
        "target": "*",
        "kind": "formal_paths",
        "role": "required",
        "status": "conflict" if gaps else "consistent",
        "missing": gaps,
        "veto": False,
    }


def evaluate(
    b: Brief,
    model: policy.Candidate,
    scope: dict,
    profile: audit.Profile,
    *,
    readout=False,
):
    """All evidence is reported. Only binding evidence enters the selector."""
    if scope["formal"] != [list(c) for c in b.clauses()] or scope["inputs"] != list(
        b.required
    ):
        raise ValueError("Changed formal obligations")
    prior = {interpret.identity(c): c for c in model.findings}
    if len(prior) != len(model.findings):
        raise ValueError("Repeated grade")
    tests = [test_clause(profile, c, prior, readout) for c in scope["clauses"]]
    hard = [c for c in tests if c["role"] in {"required", "forbidden"}]
    if [interpret.identity(c) for c in hard] != [
        interpret.identity(c) for c in scope["checks"]
    ]:
        raise ValueError("Missing scientific obligation")
    grades = (formal(b, profile), *hard)
    entry = replace(
        model, findings=grades, earlier=(), pattern=policy.signature(profile, grades)
    )
    extra = [c for c in tests if c["role"] not in {"required", "forbidden"}]
    return entry, extra


def profile_for(b: Brief, rows: list[dict], record: dict):
    """Materialize through the fitted typed representation, including readouts."""
    return determine.common(b, rows, record)[1]
