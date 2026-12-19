"""Optional independent guard on frozen release-2 exports.

Call review once on the exact fitting complement. Persist its verdict and the
export digest together. Only a passing review should be admitted by the caller.
Prediction takes no training data and checks the actual returned samples afresh.
"""

from __future__ import annotations

import re

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_training

from . import basis, construct, flow_search, guard_probes, language, locks
from . import guard_replay as replay
from .guard_probes import Probe
from .topology import Fact, Graph

VERSION = "graph-export-guard-1"


def implementation() -> dict:
    """Identity for the wrapper to pin alongside its own release implementation."""
    return locks.plain(
        {
            "version": VERSION,
            "code": locks.revision("guard", "guard_replay", "guard_probes"),
            "probes": guard_probes.POLICY,
            "fixed_extra_grid": replay.FIXED_AUDIT,
        }
    )


def _clauses(prompt: str, contract: dict) -> list[list[Probe]]:
    """Recover the literal distinction collapsed by the frozen language reader."""
    # The frozen reader must have already accepted every sentence. Require the
    # same sources, order of disjunctions and targets before enriching any role.
    out = []
    for raw in re.split(r"\.\s+|\n+", prompt.strip()):
        line = raw.strip().removesuffix(".")
        match = re.fullmatch(
            r"(.+) (?i:must (?:influence|affect)) (\w+)"
            r"(?: (?i:through (?:a )?(hidden state|memory)))?",
            line,
        )
        if match:
            kind = {None: "path", "hidden state": "hidden", "memory": "memory"}[
                match[3].lower() if match[3] else None
            ]
            out.append(
                [
                    Probe(s, match[2], kind)
                    for s in sorted(re.split(" (?i:or) ", match[1]))
                ]
            )
    projected = [
        [
            Fact(q.source, q.target, "path" if q.kind == "path" else "delayed_path")
            for q in clause
        ]
        for clause in out
    ]
    if locks.plain(projected) != locks.plain(contract["required"]):
        raise ValueError("path_interpretation_mismatch")
    return out


def _paths(engine: str, model: dict) -> tuple[frozenset, frozenset]:
    """Separate distinct dynamic intermediates from unobserved intermediates."""
    labels = frozenset(model["contract"]["targets"])
    eqs = model["equations"]
    if [e["output"] for e in eqs] != model["contract"]["targets"]:
        raise ValueError("target_order_mismatch")
    if engine == "portable":
        graph = construct.full_graph(eqs)
        hidden = graph.states - {basis.anchor(y) for y in labels}
    else:
        graph = flow_search.graph(eqs)
        hidden = frozenset(guard_probes.intermediates(model))
    facts = graph.support(labels)
    if any(Fact(*x) in facts for x in model["contract"]["excluded"]):
        raise ValueError("prohibited_path")
    if engine == "continuous":
        facts = Graph(hidden | labels, graph.edges, graph.initial).support(labels)
    # Preserve the direction and membership of every edge. Change only which
    # vertices are allowed to certify a delayed path.
    latent = Graph(hidden, graph.edges, graph.initial).support(labels)
    return facts, latent


def _check_paths(
    model: dict, engine: str, clauses: list, events: list, forecasts: list
) -> tuple[list[dict], list[str]]:
    facts, hidden = _paths(engine, model)
    cache = {}
    checks = []
    reasons = []
    for clause in clauses:
        candidates = []
        for p in clause:
            f = Fact(p.source, p.target, "path" if p.kind == "path" else "delayed_path")
            available = hidden if p.kind == "hidden" else facts
            if p not in cache:
                cache[p] = (
                    guard_probes.probe(model, engine, p, events, forecasts)
                    if f in available
                    else {"status": f"{p.kind}_missing"}
                )
            candidates.append({"source": p.source, **cache[p]})
        passed = any(q["status"] == "witnessed" for q in candidates)
        checks.append(
            {
                "target": clause[0].target,
                "kind": clause[0].kind,
                "any_of": candidates,
                "passed": passed,
            }
        )
        if not passed:
            reasons.extend(q["status"] for q in candidates)
    return checks, sorted(set(reasons))


def _alternative(
    choice: dict,
    model: dict,
    index: int,
    c: dict | None,
    clauses: list,
    events: list[dict],
) -> dict:
    """No support is dropped, substituted or promoted on failure."""
    engine = choice["engine"]
    if c is not None:
        if content_hash(c) != content_hash(model["contract"]):
            raise ValueError("model_contract_mismatch")
        if model["graph_review"]["admissible"] is not True:
            raise ValueError("model_not_admitted")
    forecasts = [replay.singleton(choice, model, index, event) for event in events]
    minima = {y: min(min(q[y]) for q in forecasts) for y in forecasts[0]}
    tests, reasons = (
        ([], [])
        if c is None
        else _check_paths(model, engine, clauses, events, forecasts)
    )
    return {
        "verdict": "abstain" if reasons else "pass",
        "reasons": reasons,
        "claims": tests,
        "events": len(events),
        "minimum": minima,
    }


def review(export: dict, prompt: str, rows: list[dict]) -> dict:
    """Review every alternative against a single public training complement."""
    report = {
        "version": VERSION,
        "verdict": "abstain",
        "scope": "unverified",
        "reasons": [],
        "alternatives": [],
        "export": None,
    }
    try:
        if isinstance(export, dict) and isinstance(export.get("artifact_sha256"), str):
            report["export"] = export["artifact_sha256"]
        choice, models = replay.issued(export)
        train = orion_training.public_rows(prompt, rows)
        if content_hash([prompt, train]) != export["public"]:
            raise ValueError("training_complement_mismatch")
        engine = choice["engine"]
        if (engine in replay.PORTABLE) != language.portable(prompt):
            raise ValueError("prompt_route_mismatch")
        c = None
        clauses = []
        if engine in replay.PORTABLE:
            c = language.interpret(prompt, train)
            clauses = _clauses(prompt, c)
            report["scope"] = "public_paths_and_finite_grid"
        else:
            report["scope"] = "legacy_graph_receipt_and_finite_grid_only"
        events = [inputs(r) for r in train]
        for i, model in enumerate(models):
            try:
                check = _alternative(choice, model, i, c, clauses, events)
            except replay.FAILURES as exc:
                check = {"verdict": "abstain", "reasons": [_reason(exc)], "claims": []}
            report["alternatives"].append({"alternative": i, **check})
            report["reasons"].extend(check["reasons"])
        report["reasons"] = sorted(set(report["reasons"]))
        if not report["reasons"]:
            report["verdict"] = "pass"
        return locks.plain(report)
    except replay.FAILURES as exc:
        return {
            "version": VERSION,
            "verdict": "abstain",
            "scope": "unverified",
            "export": report["export"],
            "reasons": [_reason(exc)],
            "alternatives": [],
        }


def _reason(exc: Exception) -> str:
    """Do not echo untrusted values from arbitrary exception messages."""
    if str(exc) in {
        "Model leaves a declared output domain",
        "Leaves declared domain on refined grid",
    }:
        return "output_domain_violation"
    if type(exc) is ValueError and re.fullmatch("[a-z_]{3,48}", str(exc)):
        return str(exc)
    return "guard_check_failed"


def predict(export: dict, events: list[dict], *, alternative: int = 0) -> list[dict]:
    """Deploy a reviewed export, with independent grids and fail-closed output."""
    try:
        choice, models = replay.issued(export)
        if not isinstance(events, list) or not events:
            raise ValueError("empty_or_invalid_events")
        if type(alternative) is not int or not 0 <= alternative < len(models):
            raise ValueError("invalid_alternative")
        return [
            replay.singleton(choice, models[alternative], alternative, e)
            for e in events
        ]
    except replay.FAILURES as exc:
        raise ValueError(_reason(exc)) from exc
