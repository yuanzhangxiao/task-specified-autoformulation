"""Select obligations globally and interpret only selected clauses in reading order."""

from __future__ import annotations

if __package__:
    from autoformalism.research import staged_reader as stages
else:
    import staged_reader as stages


def interpret(data: dict, selector: dict, ask: stages.Ask) -> dict:
    """Use the public list question, then the staged reader's inventory and roles."""
    lines = dict(sorted(data["lines"].items(), key=lambda p: int(p[0][1:])))
    issues = []
    result = ask("selection", selector)
    if result is None:
        issues.append("selection incomplete")
        effects = []
    else:
        stages.validate(selector["schema"], result)
        effects = result["effects"]
    quantities, notes = stages._inventory(lines, data["channels"], True, ask, issues)
    dictionary = {
        n: {"name": entry["phrase"], "group": entry["group"]}
        for n, entry in sorted(quantities.items())
    }
    claims, relations, ledger = {}, {}, []
    for effect in sorted(effects, key=lambda e: int(e["evidence"][1:])):
        line, force = effect["evidence"], effect["force"]
        if force == "context":
            continue
        slot = f"m{len(ledger) + 1}"
        claims[slot] = {"force": force, "evidence": [line]}
        body = {
            "focus": {line: lines[line]},
            "dictionary": dictionary,
            "scope_notes": {
                k: v for k, v in notes.items() if int(k[1:]) < int(line[1:])
            },
            "previous_decisions": list(ledger),
            "obligation": force,
        }
        relation = (
            {"type": "unclear"}
            if force == "unclear"
            else stages._resolve(ask, body, issues)
        )
        relations[slot] = relation
        ledger.append({"evidence": [line], "force": force, "relation": relation})
    return {
        "quantities": quantities,
        "claims": claims,
        "relations": relations,
        "issues": issues,
        "notes": notes,
    }
