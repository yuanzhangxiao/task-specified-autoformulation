"""Project a *declared* mechanism onto mathematical building blocks.

This is a bounded reader. It never supplies a correspondence between a
domain-specific state and an anonymous one. Keep the evidence and the limits
on the projection. A successful projection is not scientific confirmation.
"""

from __future__ import annotations

import re

from autoformalism.research import formal_contract, formal_task
from autoformalism.research.prompt_only_contract import _inventory

CHANNEL = re.compile(r"^- ([A-Za-z_]\w*)\(t\): (.+?)(?: \[unit: ([^\]]+)\])?$")
# The keys are operations, not tokens used to label packets or channel names.
MARKERS = {
    "balance": r"balance|budget|conservation",
    "transport": r"transport|inflow|advection|throughput",
    "source": r"source|generation|production",
    "exchange": r"exchange|interchange|reciprocal transfer",
    "memory": r"memory|history|retention",
    "coupling": r"coupl(?:ed|ing)|interaction",
    "persistent": r"persistent|sustained|lasting",
    "nonlinear": r"nonlinear|non linear",
    "feedback": r"feedback|closed loop",
    "driver": r"input|forcing|drive|command",
    "output": r"output|target|readout|response",
}
BALANCE = {"balance", "transport", "exchange", "source"}
FEEDBACK = {
    "memory",
    "persistent",
    "coupling",
    "feedback",
    "nonlinear",
    "driver",
    "output",
}


def _requirements(text: str) -> list[str]:
    """Only treat the delimited public obligations as required phenomena."""
    lines = [s.strip() for s in text.splitlines()]
    headers = [
        i
        for i, s in enumerate(lines)
        if re.search(r"\brequired (?:mechanisms?|pathways?)\s*:\s*$", s, re.I)
    ]
    if len(headers) != 1:
        raise ValueError("A single explicit mechanism list is required")
    bullets = []
    for line in lines[headers[0] + 1 :]:
        if not line and not bullets:
            continue
        if not line.startswith(("- ", "* ")):
            break
        bullets.append(line[2:].strip())
    if not bullets:
        raise ValueError("No explicit mechanism clause")
    return bullets


def atoms(sentence: str) -> set[str]:
    """Extract role words, rejecting logical operators outside this grammar."""
    s = re.sub(r"[-\s]+", " ", sentence.lower())
    if re.search(
        r"\b(no|not|never|forbid\w*|without|only|except|or|cannot|avoid\w*|"
        r"exclude\w*|optional|absent|inhibit\w*|delay\w*|positive|negative|"
        r"sinus\w*|oscillat\w*|linear|at least|at most)\b",
        s.replace("non linear", "nonlinear"),
    ) or re.search(r"[=<>]|\(t\)|\d", s):
        raise ValueError("Unresolved qualifier or explicit binding")
    found = {k for k, v in MARKERS.items() if re.search(rf"\b(?:{v})\b", s)}
    if not found:
        raise ValueError("Unsupported mechanism clause")
    return found


def family(clauses: list[str]) -> str:
    """Match capabilities by set containment, with no name or task order tests."""
    raw = [atoms(c) for c in clauses]
    features = set.union(*raw)
    balance = BALANCE <= features <= (BALANCE | {"driver", "output", "coupling"})
    recurrent = FEEDBACK <= features <= (FEEDBACK | {"source"})
    if balance == recurrent:
        raise ValueError("No unique supported mathematical family")
    return "balance" if balance else "feedback"


def read(text: str, rows: list[dict]) -> dict:
    """Resolve public roles, preserving unknowns and checking the data schema."""
    if not rows:
        raise ValueError("No training records")
    layout = {
        "targets": "targets",
        "inputs": "external_inputs",
        "auxiliaries": "auxiliaries",
    }
    roles = {role: sorted(rows[0][key]) for key, role in layout.items()}
    if (
        any(
            r["covariates"] or any(sorted(r[k]) != roles[v] for k, v in layout.items())
            for r in rows
        )
        or len(roles["targets"]) != 1
    ):
        raise ValueError("Require one target, consistent channels and no covariates")
    desc, _ = _inventory(text, roles, channel=CHANNEL)
    folded = " ".join(text.casefold().split())
    if not (
        re.search(
            r"\b(same|common|shared|identical)\b[^.]{0,60}"
            r"\b(preparation|hidden start|hidden initial\w*)\b",
            folded,
        )
        and re.search(r"\binitial (target|output)\b", folded)
        and re.search(r"\b(piecewise[- ]linear|linearly interpolated)\b", folded)
    ):
        raise ValueError("Need shared preparation, measured start and interpolation")
    if re.search(
        r"\b(cannot|forbidden|prohibited|never|unrelated to the target|"
        r"must not|may not (?:use|influence|affect)|independent of|ignore|"
        r"must (?:be|remain|stay) (?:non[- ]?negative|positive))\b",
        folded,
    ):
        raise ValueError("Extra constraints require review")
    target = roles["targets"][0]
    if re.search(r"\b(non[- ]?negative|positive|bounded)\b", desc[target], re.I):
        raise ValueError("A hard target bound requires a constrained solver")
    clauses = _requirements(text)
    method = family(clauses)
    if method == "feedback" and (
        len(roles["external_inputs"]) != 1 or roles["auxiliaries"]
    ):
        raise ValueError("Feedback search currently supports one unassisted driver")
    return {
        "family": method,
        "target": target,
        "drivers": roles["external_inputs"],
        "auxiliaries": roles["auxiliaries"],
        "evidence": [{"text": c, "atoms": sorted(atoms(c))} for c in clauses],
        "preparation": "shared_initial_hidden_measured_output",
        "interpolation": "piecewise_linear",
        "assessment": "hypothesis_only",
    }


def screen(text: str, rows: list[dict]) -> dict:
    if formal_task.marked(text):
        return formal_contract.projection(formal_task.decode(text, rows))
    try:
        return {"contract": read(text, rows)}
    except ValueError as exc:
        return {"contract": None, "reason": str(exc)}
