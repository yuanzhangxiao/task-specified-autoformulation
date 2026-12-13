"""Read the controlled public pathway language without a task profile.

The input-use rule has no endpoint. Finding a responding equation belongs to
the training experiment. Signed effects, shared initialization and one-way
additive flows are assumptions of this constructor, recorded separately.
"""

from __future__ import annotations

import re

from autoformalism.judging.hybrid import extract_public_requirements
from autoformalism.research.freeze_contract import CHANNEL, _paths

_HEADINGS = {
    "Target channels:": "targets",
    "Supplied auxiliaries:": "auxiliaries",
    "Declared external inputs:": "external_inputs",
}
_USE = re.compile(
    r"(?:^|[.!?]\s+)(Use (?:these|all) (?:supplied|external) inputs "
    r"in continuous-time equations)(?=[.;])",
    re.I | re.M,
)
_POSITIVE = (
    "The search family tests positive local effects for required pathways. "
    "A regulatory pathway alone does not specify its sign."
)


def _inventory(
    prompt: str, roles: dict, *, channel: re.Pattern = CHANNEL
) -> tuple[dict, dict]:
    """Check the names in each labeled section against the public columns."""
    if set(roles) != set(_HEADINGS.values()) or not all(
        isinstance(names, list) and all(isinstance(n, str) for n in names)
        for names in roles.values()
    ):
        raise ValueError("Expected only public role lists")
    names = {role: [] for role in roles}
    descriptions, units = {}, {}
    section = None
    for line in prompt.splitlines():
        text = line.strip()
        if text in _HEADINGS:
            section = _HEADINGS[text]
        elif match := channel.fullmatch(text):
            name, desc, unit = match.groups()
            if section is None or name in descriptions:
                raise ValueError("Missing role or duplicate public channel")
            names[section].append(name)
            descriptions[name] = desc
            units[name] = unit or ""
    if (
        not names["targets"]
        or not names["external_inputs"]
        or any(sorted(names[k]) != sorted(roles[k]) for k in names)
    ):
        raise ValueError("Prompt and public channel roles differ")
    return descriptions, units


def _composition(desc: str, auxiliaries: list[str], descriptions: dict) -> str | None:
    """Match a component to the named total, before checking its unit."""
    if not re.search(r"\bcontributions?\b", desc, re.I):
        return None
    total = re.fullmatch(
        r"total (.+?)(?: rate)?, including (.+?) and (.+?) contributions",
        desc,
        re.I,
    )
    if not total:
        raise ValueError("Unresolved target composition")
    quantity, *parts = (s.casefold() for s in total.groups())
    matches = []
    for name in auxiliaries:
        component = re.fullmatch(
            r"supplied (.+?) contribution to (.+)", descriptions[name].casefold()
        )
        if component and component[1] in parts and component[2] in quantity.split("/"):
            matches.append(name)
    if len(matches) != 1:
        raise ValueError("Expected one unambiguous supplied contribution")
    return matches[0]


def _domain(desc: str, component: str | None) -> str:
    """Give the reason for a lower bound or abstain on unsupported quantities."""
    if re.search(r"\bnon[- ]?negative\b", desc, re.I):
        return "Explicit nonnegative declaration"
    if not re.search(r"\b(signed|net|deviation|change|difference)\b", desc, re.I):
        if desc.casefold().endswith(" concentration"):
            return "Assume an absolute concentration is nonnegative"
        if component:
            return "Assume one-way additive contributions to the total"
    raise ValueError(f"Unsupported target domain for {desc!r}")


def parse_contract(prompt: str, roles: dict) -> dict:
    """Extract declared pathways, compositions and input obligations from prose."""
    descriptions, units = _inventory(prompt, roles)
    use = _USE.findall(prompt)
    if len(use) != 1:
        raise ValueError("Unresolved external input use")
    requirements = [
        {"id": f"path_{i}", "text": r.text}
        for i, r in enumerate(extract_public_requirements(prompt).requirements, 1)
    ]
    # The mechanism/pathway noun does not change either endpoint. Keep the
    # original sentence as evidence for any downstream checks.
    clauses = [
        row
        | {
            "text": re.sub(
                r"^a causal mechanism through which\b",
                "a causal pathway through which",
                row["text"],
                flags=re.I,
            )
        }
        for row in requirements
    ]
    paths = _paths(clauses, roles | {"descriptions": descriptions})
    if not paths or len(paths) != len(requirements):
        raise ValueError("Unresolved public pathway")
    directions = []
    for row, path in zip(requirements, paths, strict=True):
        delayed = path["kind"] == "delayed_path"
        if re.search(r"\b(no|not|negative|inhibitory|inhibits)\b", row["text"], re.I):
            raise ValueError("Unsupported pathway sign or negation")
        directions.append(
            {
                "id": row["id"],
                "public_requirement": row["text"],
                "source": path["source"],
                "driver": path["source"],
                "target": path["target"],
                "kind": "delayed_action" if delayed else "causal_response",
                "expected_sign": 1,
                "readout": "output",
                "sign_basis": _POSITIVE,
                "interpretation": "Local effect through the generated equations",
            }
        )
    domains = {}
    for target in roles["targets"]:
        desc = descriptions[target]
        source = _composition(desc, roles["auxiliaries"], descriptions)
        domains[target] = _domain(desc, source)
        if source is None:
            continue
        if units[source] != units[target]:
            raise ValueError("Contribution and total units differ")
        rid = f"composition_{source}_{target}"
        requirements.append({"id": rid, "text": f"{desc}. {descriptions[source]}"})
        paths.append(
            {"requirement_id": rid, "kind": "path", "source": source, "target": target}
        )
    return roles | {
        "mode": "system",
        "descriptions": descriptions,
        "units": units,
        "initialization_mode": "shared_causal_initialization",
        "requirements": requirements,
        "required_paths": paths,
        "directions": directions,
        "required_inputs": list(roles["external_inputs"]),
        "input_evidence": use[0],
        "target_domains": dict.fromkeys(domains, "nonnegative"),
        "domain_evidence": domains,
        "assumptions": [
            _POSITIVE,
            "Interpret the instruction to use supplied inputs as covering each "
            "declared external input. It does not specify the receiving targets.",
            "Initialize from observed start values and shared parameters.",
            "Represent named totals as a supplied contribution plus a nonnegative "
            "generated contribution. Other targets are differential states.",
        ],
    }
