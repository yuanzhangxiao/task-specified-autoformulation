"""Narrow public policy deductions after the language reading."""

from __future__ import annotations

import re
from copy import deepcopy

from autoformalism.research import explicit_policies as literal
from autoformalism.research import grounded_reader as reader


def _all_inputs(lines: dict, inputs: dict, prior: dict) -> tuple[str, str] | None:
    """Require agreement on a single list, universal scope and a use directive."""
    names = set(inputs)
    rule = reader._collective(lines, names, None)
    if not rule or not any(
        d["value"] in {"unspecified", "unresolved"} for d in inputs.values()
    ):
        return None
    # A shared citation identifies the antecedent, never a use requirement.
    citations = {d["evidence"] for d in inputs.values()} - {rule}
    if len(citations) != 1:
        return None
    source = next(iter(citations))
    if (
        reader._collective(
            lines, names, {"scope": "all", "source": source, "rule": rule}
        )
        != rule
    ):
        return None
    ids = list(lines)
    between = ids[ids.index(source) + 1 : ids.index(rule)]
    if not any(
        re.search(r"\b(?:each|every|all) (?:external )?inputs?\b", lines[key], re.I)
        and not reader.QUALIFIED.search(lines[key])
        for key in between
    ):
        return None
    for key, line in lines.items():
        if key in (source, rule):
            continue
        if any(reader.audit.mentions(line, n) for n in names):
            return None
        if re.search(r"\b(?:inputs?|signals?|them|they)\b", line, re.I) and re.search(
            r"\b(?:if|not|cannot|can|may|might|could)\b", line, re.I
        ):
            return None
    # Never reopen a veto introduced by a contradiction or a missing reply.
    initial = prior.get("initial", {}).get("inputs") or {}
    for name, item in inputs.items():
        if item["value"] == "forbidden" or (
            item["value"] != "required" and item["evidence"] != source
        ):
            return None
        follow = prior.get("followups", {}).get("inputs." + name)
        if initial.get(name, {}).get("value") in {"forbidden", "unresolved"}:
            return None
        if follow and follow["value"] == "forbidden":
            return None
        if item["value"] == "unresolved" and not (
            initial.get(name, {}).get("value") == "unspecified"
            and follow == item
            and (prior.get("answers", {}).get("inputs") or {}).get(name) == item
        ):
            return None
    return source, rule


def _measured(lines: dict, targets: list[str]) -> str | None:
    """Resolve a literal measurement of a named target using the existing grammar."""
    if len(targets) != 1:
        return None
    target = re.escape(targets[0])
    hits = []
    for key, line in lines.items():
        if not re.search(r"\b(?:first|initial\w*|measurement|reading)\b", line, re.I):
            continue
        if reader.QUALIFIED.search(line) or literal._QUALIFIED.search(line):
            return None
        normalized, count = re.subn(
            rf"(?i:\b(reading|measurement) of ){target}(?!\w)",
            r"target \1",
            line.replace("`", ""),
        )
        if count == 1 and literal._MEASURED.fullmatch(normalized.rstrip(".")):
            hits.append(key)
    return hits[0] if len(hits) == 1 else None


def refine(
    text: str, rows: list[dict], answers: dict, *, prior: dict | None = None
) -> tuple[dict, list[str]]:
    """Return copied claims and a trace, without changing bindings or raw replies."""
    reader.clauses._policy(text, rows, answers)
    data = reader.clauses._context(text, rows)
    result = deepcopy(answers)
    notes: list[str] = []
    scope = _all_inputs(data["lines"], result["inputs"] or {}, prior or {})
    if scope:
        source, rule = scope
        for name in sorted(result["inputs"]):
            reader.role_reader._change(
                result,
                "inputs." + name,
                {"value": "required", "evidence": rule},
                notes,
                f"explicit use of the entire list in {source}",
            )
    conditions = result["conditions"]
    if conditions and conditions["initial_reading"]["value"] == "unspecified":
        key = _measured(data["lines"], data["channels"]["targets"])
        if key:
            reader.role_reader._change(
                result,
                "initial_reading",
                {"value": "explicit", "evidence": key},
                notes,
                "literal measurement of the named target",
            )
    return result, notes
