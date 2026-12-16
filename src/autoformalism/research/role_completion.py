"""Recover an anonymous role only if a unique one-field repair forces it."""

from __future__ import annotations

import json

from autoformalism.research import grounded_reader as reader


def complete(packet: dict, raw: dict | None) -> tuple[dict | None, str | None]:
    """Leave missing, uncited, valid and ambiguous assignments intact.

    Consider every single-role substitution allowed by this type, before
    consulting citation availability. Never choose a new named quantity or
    infer an absent mechanism. The ordinary policy still judges the result.
    """
    role, issues = reader.unpack(packet, raw)
    if raw is None or issues != ["Incompatible roles"]:
        return raw, None
    context = json.loads(packet["messages"][1]["content"])
    choices = reader.clauses._choices(context["channels"])[role["kind"]]
    alternatives = [
        (field, name)
        for field, options in choices.items()
        for name in options
        if name != role[field]
        and not reader.role_reader._invalid_roles(role | {field: name})
    ]
    if len(alternatives) != 1:
        return raw, None
    ((field, name),) = alternatives
    if name != "latent":
        return raw, None
    binding = {"channel": name, "source": "none"}
    update = {"relation": raw["relation"] | {field: binding}}
    if reader.unpack(packet, update)[1]:
        return raw, None
    return update, field
