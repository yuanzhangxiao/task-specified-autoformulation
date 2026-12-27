"""Compile a typed specification without reading trajectories or candidate graphs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict

from scripts.feedback_paths.public import Brief
from scripts.joint_construction import requirements
from scripts.process_evidence import clauses, interpret

from . import questions as q
from . import reading

# Logical entailments within the property language. These are deliberately
# narrower than the alternative scientific readings sampled in PROJECTIONS.
ENTAILS = {
    "exclusive_relay": {"hidden_relay"},
    "positive_relay": {"hidden_relay", "positive_path"},
    "negative_relay": {"hidden_relay", "negative_path"},
    "increases_rate": {"positive_path"},
    "decreases_rate": {"negative_path"},
    **{
        k: {"return_loop"}
        for k in (
            "positive_loop",
            "negative_loop",
            "inhibitory_return",
            "excitatory_return",
        )
    },
}
OPTIONAL = {"unstated", "permitted", "optional"}
DISPUTED = {"unclear", "inconsistent"}


def identity(line: str, p: q.Probe) -> tuple[str, ...]:
    """Use the runtime spelling of the upstream test."""
    return (
        line,
        p.source,
        p.target,
        ("hidden_relay" if p.kind == "upstream" else p.kind),
    )


def _claim(key, text, origin, result):
    line, s, t, k = key
    return {
        "citation": line,
        "quote": text,
        "source": s,
        "target": t,
        "kind": k,
        "origin": origin,
        "reading": result["status"],
        "votes": result["votes"],
    }


def verified(code: str, b: Brief, bound: dict, rows: list[dict]) -> dict:
    """Bind every vote to its source, endpoints and question, including shadows."""
    expected = reading.scientific(code, b, bound["strict"])
    out = {}
    for item, r in zip(expected, rows, strict=True):
        if any(r[field] != value for field, value in asdict(item).items()):
            raise ValueError("Different statement, endpoint or property")
        decision = q.consensus(item.statement, r["ballots"])
        if any(r[k] != v for k, v in decision.items()):
            raise ValueError("Vote disagrees with receipts")
        key = identity(item.citation, item.probe)
        if key in out:
            raise ValueError("Duplicate vote")
        out[key] = decision
    return out


def _assign(rec: dict, nominated: bool):
    kind = rec["kind"]
    label = rec["reading"]
    if nominated and kind == "exclusive_relay":
        return "required"
    if label in OPTIONAL:
        return "optional"
    if label in DISPUTED:
        return "review"
    if label not in ("required", "forbidden"):
        raise ValueError("Unknown scope")
    return label


def _reduce(decisions: dict) -> list:
    """Retain weaker claims when the stronger wiring is optional, and vice versa."""
    problems = set()
    implied = defaultdict(list)
    for (line, s, t, k), rec in decisions.items():
        if rec["role"] != "required":
            continue
        for other in ENTAILS.get(k, ()):
            implied[s, t, other].append([line, k])
        implied[s, t, k].append([line, k])
    for (line, s, t, k), rec in decisions.items():
        related = implied.get((s, t, k), ())
        if rec["role"] == "forbidden" and related:
            problems.add(("contradictory readings", line, s, t, k))
        parents = [kind for ref, kind in related if ref == line and kind != k]
        if parents and rec["role"] != "forbidden":
            rec.update(role="entailed", by=sorted(parents))
    return sorted(problems)


def resolve(b: Brief, bound: dict, votes: dict) -> dict:
    """Resolve modalities before model scoring. Do not infer a law from metadata."""
    text = clauses.statements(b)
    strict = {interpret.identity(c): c for c in bound["strict"]}
    if len(strict) != len(bound["strict"]):
        raise ValueError("Repeated nomination")
    requirements.coverage(
        b, {"claims": bound["strict"], "missing": [], "uncovered": {}}
    )
    agenda = {
        identity(line, p)
        for line, ps in reading.nominations(b, bound["strict"]).items()
        for p in ps
    }
    if not agenda <= votes.keys():
        raise ValueError("Incomplete scope")
    outcome = {}
    issues = []
    for key in sorted(strict.keys() | agenda):
        line, _, _, k = key
        if line not in text:
            row = _claim(
                key,
                strict[key]["quote"],
                "outside requirements",
                {"status": "unstated", "votes": []},
            )
        else:
            row = _claim(
                key,
                text[line],
                "nominated" if key in strict else "alternative",
                votes[key],
            )
        row["role"] = _assign(row, key in strict)
        if k == "exclusive_relay" and key in strict and row["reading"] != "required":
            issues.append(("protected exclusivity disputed", *key))
        outcome[key] = row
    issues.extend(_reduce(outcome))
    for key, rec in outcome.items():
        if rec["role"] == "review" and key in strict:
            issues.append(("unresolved nomination", *key))
    if not bound["coverage"]["cited_all_bullets"]:
        issues.append(("prior coverage gap",))
    mandatory = [v for v in outcome.values() if v["role"] in {"required", "forbidden"}]
    completeness = requirements.coverage(
        b, {"claims": mandatory, "missing": issues, "uncovered": {}}
    )
    return {
        "formal": [list(c) for c in b.clauses()],
        "inputs": list(b.required),
        "clauses": list(outcome.values()),
        "checks": mandatory,
        "coverage": completeness,
        "issues": [list(v) for v in issues],
        "audit_only": [
            _claim(k, text[k[0]], "grid", votes[k])
            for k in sorted(votes.keys() - agenda)
        ],
    }


def compile_all(briefs: dict, bindings: dict, book: dict) -> dict:
    """No access to the independent key, training curves or model grades."""
    panels = defaultdict(list)
    for row in book["rows"]:
        if row["panel"] == "public":
            panels[row["identifier"]].append(row)
    if briefs.keys() != bindings.keys() or briefs.keys() != panels.keys():
        raise ValueError("Mismatched tasks")
    return {
        k: resolve(b, bindings[k], verified(k, b, bindings[k], panels[k]))
        for k, b in sorted(briefs.items())
    }
