"""Frozen candidate interpreter for short mechanism descriptions with channel roles."""

from __future__ import annotations

from autoformalism.research import formal_language, formal_relations, selected_reader
from autoformalism.research.staged_reader import Ask

MODEL = "openai/gpt-oss-120b"
REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"


def packet(text: str, channels: dict[str, list[str]]) -> dict:
    """Build the exact two-model study input from the public description."""
    data = {"channels": channels, "lines": formal_language.clauses.clauses(text)}
    if len(data["lines"]) > 10:
        raise ValueError("Study of short specifications only")
    if set(formal_language.validate(data)) & {"?", "none", "latent"}:
        raise ValueError("Reserved names")
    return {
        "data": data,
        "selector": formal_language.questions(data, None)["instructions"],
    }


def compile_reading(parsed: dict) -> dict:
    """Preserve flags. Distinguish a valid empty selection from a failed call."""
    contract = formal_relations.compile_contract(parsed, parsed["relations"])
    if (
        not parsed["claims"]
        and not parsed["relations"]
        and not parsed["issues"]
        and contract["issues"] == ["No claims located"]
    ):
        contract["issues"] = []
    return contract


def read(text: str, channels: dict[str, list[str]], ask: Ask) -> dict:
    """Use a cached structured model client. Never authorize fitting here."""
    task = packet(text, channels)
    raw = selected_reader.interpret(task["data"], task["selector"], ask)
    contract = compile_reading(raw)
    return {
        "status": "clarification_required" if contract["issues"] else "draft",
        "lines": task["data"]["lines"],
        "contract": contract,
    }
