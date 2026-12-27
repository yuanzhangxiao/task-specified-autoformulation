"""Post-lock comparison to an independent reading of public scientific text."""

from __future__ import annotations

from scripts.process_evidence import interpret

from . import ledger, wording

GRID = frozenset(
    {
        "accumulation",
        "shared_loss",
        "adaptation",
        "opposition",
        "hidden_relay",
        "exclusive_relay",
    }
)
NOTE = (
    "Agreements on requiring, forbidding or leaving a choice. Each reader is "
    "scored on the same full propositions, before logical implications or protected "
    "restrictions. Data dictionary suggestions are left open by rule. An unresolved "
    "vote earns no credit on a definite judgment. The table shows all propositions "
    "and scores agreement where the reviewer gave a definite judgment. The grid "
    "also tests unproposed properties. It overlaps "
    "the earlier nominations. The independent judgment comes from a separate AI review."
)


def identity(r: dict):
    line, source, target, kind = interpret.identity(r)
    if kind == "upstream":
        kind = "hidden_relay"
    return line, source, target, kind


def indexed(rows):
    values = {}
    for row in rows:
        key = identity(row)
        if key in values:
            raise ValueError("Duplicate public proposition")
        values[key] = row
    return values


def attach(system: dict, group: str, labels: list[dict]) -> list:
    """Match the citation, endpoints and predicate, never just a task index."""
    ref = indexed(labels)
    readers = {}
    for mode in ledger.MODES:
        scope = system["analysis"][mode]["scope"]
        readers[mode] = indexed([*scope["clauses"], *scope["audit_only"]])
    if readers["paired"].keys() != readers["direct"].keys():
        raise ValueError("Reader questions differ")
    if group == "claims":
        expected = indexed(system["nominations"]).keys()
    elif group == "grid":
        expected = {
            q
            for q, r in readers["paired"].items()
            if q[-1] in GRID and r["origin"] != "outside requirements"
        }
    else:
        raise ValueError("Unknown comparison panel")
    if not expected or ref.keys() != expected:
        raise ValueError("Different propositions in independent review")
    comparisons = []
    for ident in sorted(expected):
        line, source, target, kind = ident
        label = ref[ident]
        if not label["reason"] or label["status"] not in wording.QUADRANTS | {
            "optional",
            "uncertain",
        }:
            raise ValueError("Missing independent text assessment")
        a, b = (readers[m][ident] for m in ledger.MODES)
        if (
            a["quote"] != b["quote"]
            or a["origin"] != b["origin"]
            or a["quote"] != label["quote"]
        ):
            raise ValueError("Sentence or nomination changed")
        comparisons.append(
            {
                "key": system["key"],
                "citation": line,
                "source": source,
                "target": target,
                "kind": kind,
                "statement": a["quote"],
                "origin": a["origin"],
                "reference": label["status"],
                "reason": label["reason"],
                "effect": label.get("public_effect"),
                "omission": label.get("omission_test"),
                "scope": label.get("scope"),
                **{m: r["reading"] for m, r in (("paired", a), ("direct", b))},
                "votes": {m: readers[m][ident]["votes"] for m in ledger.MODES},
                "policy": {
                    m: readers[m][ident].get("role", "audit") for m in ledger.MODES
                },
            }
        )
    return comparisons


def compare(rows: list[dict]):
    """Separate missing external judgments from reader abstentions."""

    def summarize(mode: str, subset):
        return wording.summary(
            [
                {
                    "reference": r["reference"],
                    "read": r[mode],
                    "votes": r["votes"][mode],
                }
                for r in subset
            ]
        )

    resolved = [r for r in rows if r["reference"] != "uncertain"]
    questions = [r for r in resolved if r["origin"] != "outside requirements"]
    return {
        "rows": rows,
        "uncertain_reference": len(rows) - len(resolved),
        **{m: summarize(m, resolved) for m in ledger.MODES},
        "public_only": {m: summarize(m, questions) for m in ledger.MODES},
    }


def panels(systems: list[dict], text: dict):
    """Score all old process nominations separately from the role-matched grid."""
    refs = text["tasks"]
    if {s["key"] for s in systems} != refs.keys() or len(systems) != len(refs):
        raise ValueError("Different tasks in independent reading")
    rows = {"claims": [], "grid": []}
    for system in systems:
        item = refs[system["key"]]
        if system["aliases"] != item["aliases"]:
            raise ValueError("Different channel bindings")
        selected = [c for c in item["claims"] if "process" in c["origin"]]
        system["independent_units"] = item["units"]
        rows["claims"].extend(attach(system, "claims", selected))
        rows["grid"].extend(attach(system, "grid", item["property_grid"]))
    return {"note": NOTE, **{g: compare(v) for g, v in rows.items()}}
