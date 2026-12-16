"""Finite-domain interpretation of an extracted obligation, without fit data."""

from __future__ import annotations

from itertools import product
from math import prod

from autoformalism.research import clause_reader as clauses
from autoformalism.research import role_evidence, role_reader
from autoformalism.research.public_interpretation import _enum, _object
from autoformalism.staged_topology import content_hash

# A limit is an abstention, never permission to solve a truncated problem.
MAX_ASSIGNMENTS = 4096
MAX_OPTIONS = 128
FLAT_MENU = 8
SPECIAL = {"none", "latent"}
UNKNOWN = {"kind": "unresolved"}

DECIDE = """Which ONE option expresses the specific highlighted scientific claim?
The options are unordered. Read the full text for definitions and exclusions.
First distinguish an obligation to model a process from an operating assumption.
Use no_requirement only for context, permissions or restrictions that demand
no modelled relationship. An explicit physical disconnection may require an
isolated store. Do not turn negligible or denied effects into mechanisms.
A path links an imposed driver to an endpoint. Use delayed_path when past
values matter, nonlinear_feedback_memory when persistent coupling AND nonlinear
feedback AND memory are required. Timing of a forcing alone implies no lag.
Delayed removal means a generated driver controls depletion of a stock with
a lag. Endpoint is the total loss rate if measured, latent otherwise. Baseline
is a supplied independent contribution to that rate if present. Check this
even when it is optional. A stock and a loss rate are different.
A linked store requires transfer between stores. Its driver, threshold and
area all belong to the predicted store, as for an isolated store.
transport_source_exchange requires a single balance distinguishing all three
of external transport, internal production and exchange. Generic balances
or transfers alone do not establish this.
Answer only the disputed choice. Use uncertain if the text does not distinguish
the options, is inconsistent, or none fits. Do not guess by position. Cite one
highlighted clause that states the claim or gives the contextual condition.
Use none for the citation when uncertain. Return only choice and evidence."""


def domains(data: dict, relation: dict, sources: dict | None) -> dict[str, list[str]]:
    """Restrict by trusted group, then a prior binding or a cited set of names.

    None denotes a complete staged hypothesis. For a single reading, use
    every compatible name in the cited passage. Missing evidence fixes no role.
    """
    kind = relation["kind"]
    choices = clauses._choices(data["channels"])[kind]
    result = {}
    for field, allowed in choices.items():
        symbol = relation.get(field)
        if sources is None:
            result[field] = [symbol] if symbol in allowed else []
            continue
        line = data["lines"].get(sources.get(field), "")
        if (
            symbol in allowed
            and symbol not in SPECIAL
            and role_evidence.mentions(line, symbol)
        ):
            names = [
                n
                for n in allowed
                if n not in SPECIAL and role_evidence.mentions(line, n)
            ]
            # A reported loss can coincide with a stock or regulator in an
            # invalid reply. Keep the unobserved option available in that case.
            if "latent" in allowed and role_reader._invalid_roles(relation):
                names.append("latent")
            result[field] = names
        else:
            result[field] = list(allowed)
    return result


def solve(
    data: dict,
    readings: list[tuple[dict, dict | None]],
    forbidden=(),
    *,
    open_type: bool = False,
) -> dict:
    """Enumerate the union of evidence-compatible assignments. No voting."""
    groups = data["channels"]
    choices = clauses._choices(groups)
    outside = set(forbidden)
    names = [v for group in groups.values() for v in group]
    if (
        len(set(names)) != len(names)
        or set(names) & SPECIAL
        or not outside <= set(groups["external_inputs"])
    ):
        raise ValueError("Nonunique, reserved or invalid channel")
    hypotheses = []
    for relation, sources in readings:
        kind = relation["kind"]
        if kind not in choices or set(relation) != {"kind", *choices[kind]}:
            raise ValueError("Unknown relationship or incomplete fields")
        if kind != "unresolved":
            hypotheses.append((kind, domains(data, relation, sources)))
    # A stand-alone classification with no link between named quantities
    # may describe context alone or have missed the interacting quantities.
    if open_type or (
        len(readings) == 1
        and hypotheses
        and readings[0][1] is not None
        and len(hypotheses[0][1]) < 2
    ):
        hypotheses = [(k, opts) for k, opts in choices.items() if k != "unresolved"]
    total = sum(prod(len(v) for v in fields.values()) for _, fields in hypotheses)
    audit = {
        "domains": [list(h) for h in hypotheses],
        "upper_bound": total,
        "options": {},
    }
    if total > MAX_ASSIGNMENTS:
        return audit | {"status": "over_budget"}
    valid = {}
    for kind, fields in hypotheses:
        for values in product(*fields.values()):
            option = {"kind": kind, **dict(zip(fields, values, strict=True))}
            if (
                role_reader._invalid_roles(option)
                or option.get("driver") in outside
                or any(
                    n not in SPECIAL
                    and not any(
                        role_evidence.mentions(line, n)
                        for line in data["lines"].values()
                    )
                    for n in values
                )
            ):
                continue
            valid[content_hash(option)] = option
    if len(valid) > MAX_OPTIONS:
        return audit | {"status": "over_budget"}
    options = {f"R{i}": valid[h] for i, h in enumerate(sorted(valid), 1)}
    status = {0: "unresolved", 1: "unique"}.get(len(options), "question")
    return audit | {"status": status, "options": options}


def _matching(edges: dict[str, set[str]], fixed: str, choice: str) -> bool:
    """Can an assignment extend to distinct obligations in the entire document?"""
    owners = {choice: fixed}

    def extend(slot: str, seen: set[str]) -> bool:
        for value in sorted(edges[slot]):
            if value in seen:
                continue
            seen.add(value)
            owner = owners.get(value)
            if owner is None or (owner != fixed and extend(owner, seen)):
                owners[value] = slot
                return True
        return False

    return all(extend(s, set()) for s in edges if s != fixed)


def distinct(plans: dict[str, dict]) -> dict[str, dict]:
    """Prune unsupported combinations. A context-only clause consumes no role."""
    if any(not p["options"] for p in plans.values()):
        return plans
    keys = {
        s: {
            name: (
                f"skip:{s}" if opt["kind"] == "no_requirement" else content_hash(opt)
            )
            for name, opt in p["options"].items()
        }
        for s, p in plans.items()
    }
    edges = {s: set(idx.values()) for s, idx in keys.items()}
    result = {}
    for s, p in plans.items():
        keep = [
            p["options"][name]
            for name, key in keys[s].items()
            if _matching(edges, s, key)
        ]
        options = {f"R{i}": opt for i, opt in enumerate(keep, 1)}
        status = {0: "conflict", 1: "unique"}.get(len(options), "question")
        result[s] = p | {
            "status": status,
            "options": options,
            "removed_by_matching": len(edges[s]) - len(keep),
        }
    return result


def question(data: dict, evidence: list[str], plan: dict) -> dict | None:
    """Expose only public clauses and the surviving alternatives."""
    if not evidence or not set(evidence) <= data["lines"].keys():
        raise ValueError("Missing or unknown obligation")
    if plan["status"] != "question":
        return None
    options = plan["options"]
    context = {k: data[k] for k in ("lines", "channels")} | {"highlighted": evidence}
    if len(options) > FLAT_MENU:
        # Display the domains once per kind. Projection can lose correlations,
        # so the response must still belong to the exact set below.
        by_kind = {}
        for option in options.values():
            for field, value in option.items():
                group = by_kind.setdefault(option["kind"], {})
                if field != "kind":
                    group.setdefault(field, set()).add(value)
        compact = {
            kind: {f: sorted(values) for f, values in fields.items()}
            for kind, fields in sorted(by_kind.items())
        }
        variants = [
            _object(
                {"kind": _enum([kind])}
                | {k: _enum(v) for k, v in fields.items() if len(v) > 1}
            )
            for kind, fields in compact.items()
        ]
        variants.append(_object({"kind": _enum(["uncertain"])}))
        return clauses.prior._packet(
            clauses.HEADER
            + DECIDE
            + "\nOptions grouped by kind. For choice return kind and only roles "
            "with multiple values in that kind. Singletons are filled for you. "
            "Keep regulator, stock and loss distinct. Area and threshold differ.",
            context | {"options": compact},
            {"choice": {"anyOf": variants}, "evidence": _enum([*evidence, "none"])},
        )
    varying = sorted(
        k
        for k in set().union(*options.values())
        if len({v.get(k) for v in options.values()}) > 1
    )
    return clauses.prior._packet(
        clauses.HEADER + DECIDE,
        context | {"differences": varying, "options": options},
        {
            "choice": _enum([*options, "uncertain"]),
            "evidence": _enum([*evidence, "none"]),
        },
    )


def select(
    data: dict, evidence: list[str], plan: dict, reply: dict | None
) -> tuple[dict, str]:
    """Accept only a unique solution or a cited choice among enumerated ones."""
    packet = question(data, evidence, plan)
    if packet is None:
        if reply is not None:
            raise ValueError("Unexpected additional reply")
        if plan["status"] == "unique":
            return plan["options"]["R1"], "unique"
        return UNKNOWN, plan["status"]
    if reply is None:
        return UNKNOWN, "missing_review"
    clauses.prior._check(packet, reply)
    if reply["choice"] == "uncertain" or reply["evidence"] == "none":
        return UNKNOWN, "abstained"
    if isinstance(reply["choice"], dict):
        if reply["choice"]["kind"] == "uncertain":
            return UNKNOWN, "abstained"
        matches = [
            r for r in plan["options"].values() if reply["choice"].items() <= r.items()
        ]
        if len(matches) != 1:
            return UNKNOWN, "inconsistent_choice"
        return matches[0], "reviewed"
    return plan["options"][reply["choice"]], "reviewed"


def short_plan(data: dict, evidence: list[str], raw: dict | None) -> dict:
    """Use the same structured 20B first reading as the prior study."""
    if raw is None:
        return solve(data, [])
    clauses.prior._check(role_evidence.relation_packet(data, evidence), raw)
    obj = raw["relation"]
    names = {k: v["channel"] for k, v in obj.items() if k != "kind"}
    sources = {k: obj[k]["source"] for k in names}
    return solve(data, [({"kind": obj["kind"], **names}, sources)])


def citations(data: dict, relation: dict, raw: dict | None) -> dict:
    """Recover only literal pointers. Never invent one of multiple locations."""
    earlier = (raw or {}).get("relation", {})
    sources = {}
    for field, name in relation.items():
        if field == "kind" or name in SPECIAL:
            continue
        matches = [
            i for i, s in data["lines"].items() if role_evidence.mentions(s, name)
        ]
        old = earlier.get(field, {})
        if old.get("channel") == name and old.get("source") in matches:
            sources[field] = old["source"]
        elif len(matches) == 1:
            sources[field] = matches[0]
        else:
            sources[field] = None
    return sources
