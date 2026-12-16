"""Reopen relationship types and require a source for each assigned role."""

from __future__ import annotations

import re

from autoformalism.research import clause_reader as clauses
from autoformalism.research.public_interpretation import _enum, _object

REVIEW = """Independently interpret the highlighted text. First identify the
actor, the process and what it acts on in that clause. Then bind them to the
document's channel descriptions, preserving the distinction between an imposed
signal and a quantity generated within the system. Two quantities can describe
the same substance. The subject of a regulating action can be a target even if
a related external input is available. An instruction to use an external input
somewhere does not identify the effect it drives.

Return {"relation":{"kind":...}} with the applicable role fields. Each role
has "channel" and "source". Cite a numbered line containing the exact channel
symbol and describing its identity. The line may be outside the highlight.
For a missing channel (latent or none) cite "none". Choose unresolved if there
is no unique supported interpretation. Never infer a relation solely from a
list of signals, typical scientific behavior or the order of the columns.

Kinds:
- no_requirement if the highlight only gives an assumption, parameter sharing,
  operating condition, sign constraint, availability, permission or prohibition
  without requiring a modelled relationship. An explicit disconnection can
  establish isolated_storage. Never turn a denied effect into a positive one.
- delayed_removal when a generated regulator controls a loss with a delay. The
  driver is the regulating TARGET. Stock is the TARGET being depleted. Endpoint
  is the TOTAL loss rate if a target, otherwise latent, even if the loss has a
  symbol. Baseline is the auxiliary described as the independent or background
  component of this loss, including an optional such auxiliary, otherwise none.
- path or delayed_path ONLY for an external input acting on a target. A
  delayed_path requires an explicit lag or memory of that effect.
- nonlinear_feedback_memory for persistent coupling, nonlinear feedback and
  memory linking an external input to an output.
- isolated_storage or linked_storage when the task requires modelling an
  isolated store or transfer between stores. Use its local input as driver,
  predicted level as endpoint, and the same store's area and threshold.
- transport_source_exchange for a balance explicitly distinguishing external
  transport, state-dependent internal production and exchange. Check context
  for other parts of a single balance. Give its target as endpoint.
- unresolved if an obligation is ambiguous or none of the kinds express it.
"""
SIGN = """Which measured target, if any, represents the quantity explicitly
constrained to be nonnegative in the highlight? A sign on the quantity described
by a measured level can apply even if the symbol is defined elsewhere. Exclude
a different quantity, a deviation from it, or a rate. Never infer the sign from
the domain, units, or number of targets. Cite the explicit instruction as rule
and a line naming the target as source. Use none when no target is constrained
or unclear when the link is ambiguous, with source none."""
USE = """Is there an instruction to use the whole list of external inputs in
the model? Distinguish a direction to use them from a list, availability or
interpolation. Cite the operative instruction as rule and a line identifying
the whole set as source. Choose unclear for a subset, exception or conflict,
absent if there is no instruction. Cite none if unavailable."""


def mentions(line: str, symbol: str) -> bool:
    """Check an exact case-sensitive channel identifier, including word edges."""
    return bool(re.search(rf"(?<!\w){re.escape(symbol)}(?!\w)", line))


def relation_packet(data: dict, evidence: list[str]) -> dict:
    """Give no previous answer, benchmark ID, training values or reviewed label."""
    lines, groups = data["lines"], data["channels"]
    if not evidence or not set(evidence) <= lines.keys():
        raise ValueError("Unknown or empty evidence")
    variants = []
    for kind, roles in clauses._choices(groups).items():
        fields = {"kind": _enum([kind])}
        for role, options in roles.items():
            ids = [
                key
                for key, line in lines.items()
                if any(
                    mentions(line, n) for n in options if n not in {"none", "latent"}
                )
            ]
            fields[role] = _object(
                {"channel": _enum(options), "source": _enum([*ids, "none"])}
            )
        variants.append(_object(fields))
    return clauses.prior._packet(
        clauses.HEADER + REVIEW,
        data | {"highlighted": evidence},
        {"relation": {"anyOf": variants}},
    )


def questions(data: dict, answers: dict) -> dict:
    """Recheck every extracted relationship and any unassigned sign or input set."""
    items = (answers["mechanisms"] or {}).get("obligations", [])
    packets = {
        f"m{i}": relation_packet(data, claim["evidence"])
        for i, claim in enumerate(items, 1)
    }
    lines = data["lines"]
    signs = (answers["conditions"] or {}).get("nonnegative", {})
    ids = [
        k
        for k, s in lines.items()
        if re.search(r"\bnon-?negative\b", s, re.I)
        and not re.search(r"\b(?:declared|marked|designated|classified)\b", s, re.I)
    ]
    if ids and signs and all(x["value"] == "unspecified" for x in signs.values()):
        packets["sign"] = clauses.prior._packet(
            clauses.HEADER + SIGN,
            data | {"highlighted": ids},
            {
                "target": _enum([*signs, "none", "unclear"]),
                "rule": _enum([*ids, "none"]),
                "source": _enum([*lines, "none"]),
            },
        )
    if any(
        v["value"] in ("unspecified", "unresolved")
        for v in (answers["inputs"] or {}).values()
    ):
        packets["use"] = clauses.prior._packet(
            clauses.HEADER + USE,
            data,
            {
                "scope": _enum(["all", "absent", "unclear"]),
                "rule": _enum([*lines, "none"]),
                "source": _enum([*lines, "none"]),
            },
        )
    return packets
