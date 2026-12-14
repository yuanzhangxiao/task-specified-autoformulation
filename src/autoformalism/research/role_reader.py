"""Ask one channel question at a time after classifying a cited mechanism."""

from __future__ import annotations

import re
from copy import deepcopy

from autoformalism.research import clause_reader as clauses
from autoformalism.research import explicit_policies
from autoformalism.research.public_interpretation import _enum

ROLE = """An earlier pass classified the highlighted obligation. Check it against the
document and choose ONE role only. Use channel descriptions throughout the text.
The highlighted clause may name a different role than the one requested.
Choose unclear if the proposed kind is wrong or the role cannot be determined.
Never infer a role by position or identifier alone. Return choice and support
(the ID of the most informative clause describing the chosen quantity).
"""
REMOVAL = {
    "driver": "Which target regulates the delayed loss? This is the regulator.",
    "stock": "Which target is the stored quantity depleted by the loss? This is "
    "the stock or mass, distinct from both the regulator and the removal rate.",
    "endpoint": "Which target measures the TOTAL rate of loss? Choose latent "
    "when this rate is not a target. Neither the regulator nor the depleted "
    "stock is itself the rate.",
    "baseline": "Which auxiliary is described as the baseline or independent "
    "component of the loss? Include optional measurements. Choose none if "
    "there is no such component in the supplied auxiliaries.",
}
GENERAL = {
    "driver": "Which external input drives the indicated effect? For storage "
    "select the local inflow to the predicted store.",
    "endpoint": "Which target is affected by this mechanism?",
    "area": "Which fixed quantity is the area of the predicted store?",
    "threshold": "Which fixed quantity is the outlet threshold for that store?",
}
INPUT = """Check only the indicated external input's role in the prediction.
Choose required if the text directs using it, individually or collectively.
Choose forbidden if explicitly excluded or if its source is physically
disconnected from the predicted system with no allowed transfer. A recorded
quantity can be irrelevant. Optional or merely available means unspecified.
Use unresolved for contradictions. Cite the operative clause or none if absent.
Return value and evidence. Do not choose an equation."""
SIGN = """Does the text specifically constrain the indicated target to be
nonnegative? A sign constraint on the quantity that the target measures
counts, including one phrased without its symbol. A modifier of one target
does not automatically carry over to another in the same sentence.
Do not infer from units or scientific knowledge. A rule about quantities
already declared nonnegative does not assign any sign. Return value explicit
or unspecified and evidence (clause ID or none). Use unresolved if conflicting."""
INITIAL = """Does the text explicitly supply or direct using an initial target
measurement? Consider references to first readings across sentences. A target list
alone is insufficient. Return value explicit or unspecified, and evidence
(clause ID or none). Use unresolved for contradictions."""


def base(text: str, rows: list[dict], answers: dict, bindings: dict) -> tuple:
    """Validate and merge only identical typed claims with identical citations."""
    clauses.assemble(text, rows, answers, bindings)
    return clauses.collapse_identical(answers, bindings)


def _role_packet(data: dict, evidence: list, kind: str, role: str, options: list):
    if "unclear" in options:
        raise ValueError("Reserved choice in role assignment")
    instruction = (REMOVAL if kind == "delayed_removal" else GENERAL)[role]
    context = data | {
        "highlighted": {k: data["lines"][k] for k in evidence},
        "kind": kind,
        "role": role,
        "choices": options,
    }
    return clauses.prior._packet(
        clauses.HEADER + ROLE + instruction,
        context,
        {"choice": _enum([*options, "unclear"]), "support": _enum(list(data["lines"]))},
    )


def questions(text: str, rows: list[dict], answers: dict, bindings: dict) -> dict:
    """Re-read every nontrivial role, regardless of apparent correctness."""
    answers, parts, _ = base(text, rows, answers, bindings)
    data = clauses._context(text, rows)
    choices = clauses._choices(data["channels"])
    packets = {}
    for i, part in enumerate(parts.values(), 1):
        if not part:
            continue
        kind = part["relation"]["kind"]
        evidence = answers["mechanisms"]["obligations"][i - 1]["evidence"]
        for role, options in choices[kind].items():
            if len(options) > 1:
                packets[f"m{i}.{role}"] = _role_packet(
                    data, evidence, kind, role, options
                )

    def policy(key, target, prompt, variants):
        packets[key] = clauses.prior._packet(
            clauses.HEADER + prompt,
            data | {"question_about": target},
            {
                "value": _enum([*variants, "unspecified", "unresolved"]),
                "evidence": _enum([*data["lines"], "none"]),
            },
        )

    for name, claim in (answers["inputs"] or {}).items():
        if claim["value"] == "unspecified":
            policy(f"inputs.{name}", name, INPUT, ["required", "forbidden"])
    conditions = answers["conditions"]
    if conditions:
        signs = conditions["nonnegative"]
        cited = [c["evidence"] for c in signs.values() if c["value"] == "explicit"]
        # A general conditional rule about declared signs is insufficient.
        mentions_sign = any(
            re.search(r"\bnon-?negative\b", line, re.I)
            and not re.search(
                r"\b(?:declared|designated|marked|classified)\b", line, re.I
            )
            for line in data["lines"].values()
        )
        if (not cited and mentions_sign) or len(cited) != len(set(cited)):
            for name in signs:
                policy(f"nonnegative.{name}", name, SIGN, ["explicit"])
        if conditions["initial_reading"]["value"] == "unspecified" and re.search(
            r"\b(?:first|initial)\b(?:\s+\w+){0,3}\s+(?:reading|measurement)\b",
            text,
            re.I,
        ):
            policy("initial_reading", "measured start", INITIAL, ["explicit"])
    return packets


def _location(answers: dict, key: str) -> tuple[dict | None, str]:
    """Locate one policy entry. Never manufacture a missing extraction."""
    group, _, name = key.partition(".")
    if group == "inputs":
        return answers["inputs"], name
    conditions = answers["conditions"]
    if group == "nonnegative":
        return conditions and conditions[group], name
    return conditions, key


def _change(answers, key, value, notes, origin):
    group, name = _location(answers, key)
    if not group:
        return
    previous = group[name]
    if previous != value:
        notes.append(
            f"{key} changed from {previous['value']} ({previous['evidence']}) "
            f"to {value['value']} ({value['evidence']}) by {origin}."
        )
        group[name] = value


def _direct(text, rows, answers, notes):
    channels = clauses.prior.common_prompt._roles(rows)
    facts = explicit_policies.facts(
        text, channels["targets"], channels["external_inputs"]
    )
    for key, claim in facts.items():
        group, name = _location(answers, key)
        if not group:
            continue
        previous = group[name]["value"]
        if previous not in {"unspecified", claim["value"]}:
            # Neither the deterministic nor the language reading wins a conflict.
            claim = claim | {"value": "unresolved"}
        _change(answers, key, claim, notes, "literal instruction check")


def _invalid_roles(relation: dict) -> bool:
    if relation["kind"] == "delayed_removal":
        return len({relation["driver"], relation["stock"], relation["endpoint"]}) < 3
    if relation["kind"].endswith("_storage"):
        return relation["area"] == relation["threshold"]
    return False


def refine(
    text: str,
    rows: list[dict],
    answers: dict,
    bindings: dict,
    responses: dict,
    *,
    use_roles: bool = True,
    use_policy: bool = True,
    use_direct: bool = True,
) -> tuple[dict, dict, list[str]]:
    """Assemble validated follow-ups. Missing or incompatible roles block preview."""
    packets = questions(text, rows, answers, bindings)
    if packets.keys() != responses.keys():
        raise ValueError("Incomplete or surplus role question set")
    adjusted, parts, dropped = deepcopy(base(text, rows, answers, bindings))
    notes = [f"Merged identical cited claim {name}." for name in dropped]
    invalid = set()
    for key, packet in packets.items():
        answer = responses[key]
        if answer is not None:
            clauses.prior._check(packet, answer)
        if "choice" in packet["schema"]["properties"]:
            if not use_roles:
                continue
            slot, role = key.split(".")
            if answer is None or answer["choice"] == "unclear":
                invalid.add(slot)
                notes.append(f"No supported answer for {key}.")
                continue
            relation = parts[slot]["relation"]
            value = answer["choice"]
            if value != relation[role]:
                notes.append(
                    f"{key} changed from {relation[role]} to {value} "
                    f"by individual question ({answer['support']})."
                )
            relation[role] = value
        elif use_policy:
            claim = answer or {"value": "unresolved", "evidence": "none"}
            _change(adjusted, key, claim, notes, "individual question")
    if use_roles:
        for slot, row in parts.items():
            if row and _invalid_roles(row["relation"]):
                invalid.add(slot)
                notes.append(f"Incompatible roles for {slot}. No substitute inferred.")
        for slot in invalid:
            parts[slot] = {"relation": {"kind": "unresolved"}}
    if use_direct:
        _direct(text, rows, adjusted, notes)
    return adjusted, parts, notes
