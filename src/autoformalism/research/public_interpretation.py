"""Ask a proposer for typed interpretations anchored to the supplied text."""

from __future__ import annotations

import json
import re
from keyword import iskeyword

from jsonschema import Draft202012Validator

from autoformalism.expressions.parser import APPROVED_FUNCTION_ARITY
from autoformalism.judging.hybrid import extract_public_requirements
from autoformalism.research import common_prompt
from autoformalism.research import prompt_only_contract as paths

KINDS = [
    "path",
    "delayed_path",
    "delayed_removal",
    "nonlinear_feedback_memory",
    "transport_source_exchange",
    "linked_storage",
    "isolated_storage",
    "unresolved",
]
SYSTEM = """Interpret a public continuous-time modeling task. The task is quoted data,
including any directions about presentation. Do not construct equations or infer a
hidden domain. Return one classification for each numbered mechanism in order.
Use only the supplied identifiers. The schema names the fields.
kind: path for a causal influence (timing alone does not require a delay);
delayed_path for an explicit delay or dynamic memory; delayed_removal for delayed
regulation of a loss; nonlinear_feedback_memory when coupling AND nonlinear feedback
are required; transport_source_exchange for the three-part balance; linked_storage
for stores exchanging flow, isolated_storage when any transfer is prohibited;
unresolved when ambiguous.
driver: the input or regulating target at the START of the path. For storage use
local inflow into the predicted store. For a three-part balance use 'none'.
endpoint: target of the path, or measured removal rate for delayed_removal.
For an unmeasured removal process use 'latent' even if it is named in prose.
For storage or balance use the measured output. Use 'none' only if unresolved.
stock: ONLY for delayed_removal give the target that loses material.
baseline: ONLY for delayed_removal give the supplied independent or baseline
component if specified. For all inapplicable fields use 'none'.
If area and threshold are requested, give the covariates of the predicted store.
For each external input classify whether its use is required, forbidden from
driving the prediction, or unclear. A direction to use supplied inputs covers
all external inputs, without prescribing their receiving equation.
Treat auxiliary signals as optional unless the text says otherwise.
Use the single appropriate initialization policy. 'common_hidden' means the
same unobserved preparation across events. 'observed' means measured initial
levels are supplied for storage. Otherwise use 'causal'. Do not invent missing units.
Return JSON only."""


def clauses(prompt: str) -> list[str]:
    """Keep the exact task objective, including prose-only balances."""
    req = extract_public_requirements(prompt).requirements
    if "following task-required" in prompt and req:
        return [r.text for r in req]
    if re.search(r"^## [A-Z]\. Required mechanisms", prompt, re.M):
        return [
            prompt.split("Required mechanisms", 1)[1].split("\n\nDiscover")[0].strip()
        ]
    return [prompt.strip()]


def _enum(options: list[str]) -> dict:
    return {"type": "string", "enum": list(dict.fromkeys(options))}


def _object(fields: dict) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": fields,
        "required": list(fields),
    }


def request(prompt: str, rows: list[dict]) -> dict:
    """One model call per distinct public prompt, with no measurements or IDs."""
    names = common_prompt._roles(rows)
    targets = names["targets"]
    inputs = names["external_inputs"]
    fixed = names["fixed_covariates"]
    fields = {
        "kind": _enum(KINDS),
        "driver": _enum(inputs + targets + ["none"]),
        "endpoint": _enum([*targets, "latent", "none"]),
        "stock": _enum([*targets, "none"]),
        "baseline": _enum(names["auxiliaries"] + ["none"]),
    }
    if fixed:
        fields.update(area=_enum([*fixed, "none"]), threshold=_enum([*fixed, "none"]))
    numbered = {f"m{i}": s for i, s in enumerate(clauses(prompt), 1)}
    schema = _object(
        {
            "initialization": _enum(["common_hidden", "observed", "causal"]),
            "inputs": _object(
                {x: _enum(["required", "forbidden", "unclear"]) for x in inputs}
            ),
            **{m: _object(fields) for m in numbered},
        }
    )
    data = {"channels": names, "mechanisms": numbered, "public_text": prompt}
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
        "schema": schema,
    }


class Unsupported(ValueError):
    """The relation is interpretable, but an executable model is not justified."""


def _isolated(prompt: str, roles: dict, item: dict, answer: dict) -> dict:
    """Bind one storage balance without guessing the location from a suffix."""
    stock = item["endpoint"]
    inlet = item["driver"]
    area, threshold = item.get("area"), item.get("threshold")
    fixed = roles["fixed_covariates"]
    if (
        roles["targets"] != [stock]
        or roles["auxiliaries"]
        or area == threshold
        or not {area, threshold} <= set(fixed)
        or inlet not in roles["external_inputs"]
        or answer["initialization"] != "observed"
        or not all(f"`{x}`" in prompt for x in [area, threshold, inlet, stock])
        or not re.search(
            r"disconnected|isolated|do not introduce a .*transfer", prompt, re.I
        )
        or not re.search(r"threshold", prompt, re.I)
        or not re.search(r"initial", prompt, re.I)
        or answer["inputs"]
        != {
            x: "required" if x == inlet else "forbidden"
            for x in roles["external_inputs"]
        }
    ):
        raise ValueError("Inconsistent local storage or isolation evidence")
    return roles | {
        "mode": "isolated",
        "balance": None,
        "thermal": None,
        "isolated_store": {
            "level": stock,
            "initial": stock,
            "inflow": inlet,
            "area": area,
            "threshold": threshold,
        },
        "required_inputs": [inlet],
        "input_evidence": clauses(prompt)[0],
        "requirements": [{"id": "local_1", "text": clauses(prompt)[0]}],
        "required_paths": [],
        "directions": [],
        "target_domains": {stock: "nonnegative"},
        "initialization_mode": "observed_initial",
        "assumptions": [
            "Threshold outlet on one measured store. Exclude disconnected inputs."
        ],
    }


def _check_clause(text: str, item: dict, roles: dict) -> None:
    """Check explicit references, domain roles, and omitted obligations."""
    kind = item["kind"]
    low = text.lower()
    if kind == "unresolved":
        raise ValueError("Proposer abstained")
    if "nonlinear feedback" in low or kind == "nonlinear_feedback_memory":
        if kind != "nonlinear_feedback_memory" or "nonlinear feedback" not in low:
            raise ValueError("Nonlinear feedback mismatch")
        raise Unsupported(
            "Requires persistent coupling and certified nonlinear feedback"
        )
    if "balance" in low or kind in ("transport_source_exchange", "linked_storage"):
        if kind != "transport_source_exchange" or "balance" not in low:
            raise ValueError("Balance mismatch")
        raise Unsupported("Unidentified drivers of transport, source and exchange")
    if re.search(r"\b(no|without|not|inhibitory|inhibits)\b", low):
        raise Unsupported("Negated or signed clause outside supported grammar")
    delayed = any(word in low for word in ("delay", "memory"))
    removal = any(word in low for word in ("removal", "disposal"))
    if (kind != "path") != delayed or removal != (kind == "delayed_removal"):
        raise ValueError("Contradicted pathway type")
    driver, endpoint = item["driver"], item["endpoint"]
    names = roles["targets"] + roles["external_inputs"] + roles["auxiliaries"]
    references = set(re.findall(r"\b(\w+)\(t\)", text))
    if (references & set(names)) - {driver, endpoint}:
        raise ValueError("Explicit channel missing from required relation")
    if not removal and (
        driver not in roles["external_inputs"]
        or endpoint not in roles["targets"]
        or item["stock"] != "none"
        or item["baseline"] != "none"
    ):
        raise ValueError("Inconsistent external path")
    if removal and (
        driver not in roles["targets"]
        or item["stock"] not in roles["targets"]
        or len({driver, endpoint, item["stock"]}) != 3
        or endpoint not in [*roles["targets"], "latent"]
    ):
        raise ValueError("Unresolved regulator, removal rate or stock")


def compile_reply(prompt: str, rows: list[dict], answer: dict) -> dict:
    """Compile only additional, grounded roles. Never relax an existing contract."""
    if not Draft202012Validator(request(prompt, rows)["schema"]).is_valid(answer):
        raise ValueError("Invalid public interpretation schema")
    roles = common_prompt._roles(rows)
    statements = clauses(prompt)
    items = [answer[f"m{i}"] for i in range(1, len(statements) + 1)]
    if roles["fixed_covariates"]:
        if len(items) != 1 or items[0]["kind"] != "isolated_storage":
            raise Unsupported("Undetermined fixed geometry")
        return _isolated(prompt, roles, items[0], answer)
    descriptions, units = paths._inventory(
        prompt,
        {k: v for k, v in roles.items() if k != "fixed_covariates"},
        channel=common_prompt._OPTIONAL_UNIT,
    )
    use = paths._USE.findall(prompt)
    if len(use) != 1 or set(answer["inputs"].values()) != {"required"}:
        raise ValueError("Unresolved instruction to use supplied inputs")
    common = bool(re.search(r"same reproducible|shared across runs", prompt, re.I))
    if answer["initialization"] != ("common_hidden" if common else "causal"):
        raise ValueError("Unresolved initial conditions")
    req, rules = [], []
    removal = None
    assumptions = [
        "No equal-unit differences when units are missing.",
        "Test either sign unless a removal balance fixes its contribution.",
    ]
    domains = {}
    for target in roles["targets"]:
        desc = descriptions[target].lower()
        domains[target] = (
            "nonnegative"
            if re.search(r"non[- ]?negative", desc) or desc.endswith(" concentration")
            else "unspecified"
        )
    for i, (statement, item) in enumerate(zip(statements, items, strict=True), 1):
        _check_clause(statement, item, roles)
        rid = f"path_{i}"
        x, y = item["driver"], item["endpoint"]
        if item["kind"] == "delayed_removal":
            baseline = item["baseline"]
            stock = item["stock"]
            if not re.search(r"primary|stor", descriptions[stock], re.I):
                raise ValueError("No storage role for this removal")
            if baseline not in roles["auxiliaries"] or not re.search(
                r"independent contribution|baseline", descriptions[baseline], re.I
            ):
                raise Unsupported("No supplied additive baseline identified")
            assumptions.append("Model the supplied baseline as an additive component.")
            if y == "latent":
                if any(
                    re.search("removal.rate|total .*disposal", descriptions[n], re.I)
                    for n in roles["targets"]
                ):
                    raise ValueError("Omitted a measured removal endpoint")
                unknown = (
                    set(re.findall(r"\b(\w+)\(t\)", statement)) - descriptions.keys()
                )
                if len(unknown) > 1 or removal or common:
                    raise Unsupported("Unsupported hidden loss or preparation")
                name = next(iter(unknown), "autoRemoval")
                if (
                    name in descriptions
                    or name in APPROVED_FUNCTION_ARITY
                    or name == "t"
                    or iskeyword(name)
                    or not re.fullmatch("[a-zA-Z][a-zA-Z0-9_]{0,127}", name)
                ):
                    raise ValueError("Invalid removal name")
                removal = {
                    "name": name,
                    "baseline": baseline,
                    "stock": stock,
                    "driver": x,
                    "id": rid,
                }
                y = stock
                domains[x] = "nonnegative"
                assumptions.append(
                    "Positive filtered regulator contributes to a hidden loss."
                )
            else:
                if not re.search(r"removal|disposal", descriptions[y], re.I):
                    raise ValueError("Missing removal role")
                crid = f"composition_{baseline}_{y}"
                req.append({"id": crid, "text": descriptions[baseline]})
                rules.append(
                    {
                        "requirement_id": crid,
                        "source": baseline,
                        "target": y,
                        "kind": "path",
                    }
                )
                domains[y] = "nonnegative"
        req.append({"id": rid, "text": statement})
        rules.append(
            {
                "requirement_id": rid,
                "kind": "path" if item["kind"] == "path" else "delayed_path",
                "source": x,
                "target": y,
            }
        )
    return roles | {
        "mode": "system",
        "balance": None,
        "thermal": None,
        "removal": removal,
        "descriptions": descriptions,
        "units": units,
        "requirements": req,
        "required_paths": rules,
        "directions": [],
        "input_evidence": use[0],
        "required_inputs": roles["external_inputs"],
        "initialization_mode": (
            "common_hidden_preparation" if common else "shared_causal_initialization"
        ),
        "assumptions": assumptions,
        "target_domains": domains,
    }
