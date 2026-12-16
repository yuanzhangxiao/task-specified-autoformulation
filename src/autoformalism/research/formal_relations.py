"""Compile cited quantities and scoped scientific claims before graph generation."""

from __future__ import annotations

from collections import defaultdict

from autoformalism.research import formal_language as lang
from autoformalism.research.public_interpretation import _enum, _object
from autoformalism.staged_topology import content_hash

UNKNOWN = {"kind": "unresolved"}
POLICY = """Translate just this highlighted claim into a relationship.
The dictionary gives the name and symbol of each quantity. Copy the full
dictionary key for every participant. Identify them by meaning and location,
not order. Cross-check uncertain names against the original sentences.
Keep source and affected quantity in that order even in passive constructions.
Either may be an input, prediction, auxiliary or hidden quantity. Prediction
does not imply a differential state. Use the following vocabulary.

influence: source affects target, possibly via internal steps. Use delay
required when the target depends on earlier values, lag, persistence or
memory of the source. Otherwise leave delay unspecified. Use feedback
nonlinear only for explicit nonlinear feedback, not any nonlinear term.
removal: a regulator controls a loss of a stock. source is the regulator
itself, not an imposed input for it. rate is the total loss, latent when
unreported. background is an available independent loss component even
if its use is optional. These roles are distinct.
storage: a store with local supply, level, cross-sectional area and outlet
threshold. All four refer to the SAME store. transfer is required only for
flows between stores and excluded for disconnection.
balance: one stock with explicit transport, internal production or exchange.
Answer true only for facets requested. Do not use for transfers between stores.
context: no relationship in the passage. unclear: the relationship cannot
be identified, including when the writer leaves a choice open.
Keep obligations apart from permissions and prohibitions. If an effect is
optional or forbidden, describe that effect, without asserting it is required.
Do not invent an unmentioned specific mechanism. Return a single relation."""


def dictionary(record: dict) -> dict:
    """Use the grounded description itself as the choice, retaining its symbol."""
    result = {}
    for symbol in sorted(record["quantities"], key=content_hash):
        q = record["quantities"][symbol]
        title = f"{q['phrase']} [{symbol}]" if q["description"] else symbol
        if title in result or title in {"latent", "none"}:
            raise ValueError("Ambiguous or reserved quantity label")
        result[title] = symbol
    return result


def _schema(names: list[str]) -> dict:
    """No assumptions on which measured signals can influence one another."""

    def variant(kind, **fields):
        return _object({"type": _enum([kind]), **fields})

    forms = [variant("unclear"), variant("context")]
    if names:
        name = _enum(names)
        delay = _enum(["unspecified", "required"])
        flag = {"type": "boolean"}
        forms.extend(
            [
                variant(
                    "influence",
                    source=name,
                    target=name,
                    delay=delay,
                    feedback=_enum(["unspecified", "nonlinear"]),
                ),
                variant(
                    "removal",
                    source=name,
                    stock=name,
                    rate=_enum([*names, "latent"]),
                    background=_enum([*names, "none"]),
                    delay=delay,
                ),
                variant(
                    "balance",
                    stock=name,
                    transport=flag,
                    production=flag,
                    exchange=flag,
                ),
                variant(
                    "storage",
                    supply=name,
                    level=name,
                    area=name,
                    threshold=name,
                    transfer=_enum(["required", "excluded", "unspecified"]),
                ),
            ]
        )
    return {"anyOf": forms}


def questions(data: dict, record: dict) -> dict:
    """Request one meaning per cited claim, never a candidate ODE."""
    lang.validate(data)
    names = dictionary(record)
    catalog = {k: record["quantities"][n]["group"] for k, n in names.items()}
    schema = _schema(list(names))
    packets = {}
    for slot, claim in record["claims"].items():
        if claim["force"] in {"context", "unclear"}:
            continue
        highlighted = {k: data["lines"][k] for k in claim["evidence"]}
        literal = [
            k
            for k, n in names.items()
            if record["quantities"][n]["description"]
            and any(
                lang._phrase(s, record["quantities"][n]["phrase"])
                for s in highlighted.values()
            )
        ]
        packets[slot] = lang.clauses.prior._packet(
            lang.HEADER + POLICY,
            {
                "lines": data["lines"],
                "dictionary": catalog,
                "highlighted": highlighted,
                "force": claim["force"],
                "literal_descriptions_in_highlight": literal,
            },
            {"relation": schema},
        )
    return packets


ROLES = {
    "influence": ("source", "target"),
    "removal": ("source", "stock", "rate", "background"),
    "storage": ("supply", "level", "area", "threshold"),
    "balance": ("stock",),
    "context": (),
    "unclear": (),
}


def translate(data: dict, record: dict, replies: dict) -> dict:
    """Validate the full schema before resolving names to public identifiers."""
    packets = questions(data, record)
    if replies.keys() - packets.keys():
        raise ValueError("Unexpected relationship reply")
    names = dictionary(record)
    result = {}
    for slot, claim in record["claims"].items():
        if slot not in packets:
            result[slot] = {"type": claim["force"]}
            continue
        reply = replies.get(slot)
        if reply is None:
            result[slot] = None
            continue
        lang.clauses.prior._check(packets[slot], reply)
        rel = reply["relation"]
        result[slot] = rel | {k: names.get(rel[k], rel[k]) for k in ROLES[rel["type"]]}
    return result


def compile_contract(record: dict, relations: dict) -> dict:
    """Keep all forces in the contract. Inconsistent claims suspend admission."""
    quantities = record["quantities"]
    if (
        set(quantities) & {"none", "latent"}
        or relations.keys() != record["claims"].keys()
    ):
        raise ValueError("Ambiguous reference or incomplete claim set")
    schema = _object({"relation": _schema(list(quantities))})
    issues = list(record["issues"])
    statements = {}
    index = defaultdict(set)
    for slot, claim in record["claims"].items():
        rel = relations[slot]
        if rel is None:
            issues.append(f"{slot} missing answer")
            rel = {"type": "unclear"}
        lang.clauses.prior._check({"schema": schema}, {"relation": rel})
        kind = rel["type"]
        force = claim["force"]
        if force not in lang.FORCES or not claim["evidence"]:
            raise ValueError("Missing or invalid claim")
        if force == "unclear" or kind == "unclear":
            issues.append(f"{slot} unresolved")
        if (kind == "context") != (force == "context"):
            issues.append(f"{slot} inconsistent force")
        if kind in {"removal", "storage"}:
            keys = [rel[k] for k in ROLES[kind]]
            if len(set(keys)) != len(keys):
                issues.append(f"{slot} incompatible roles")
        statements[slot] = claim | {"relation": rel}
        # A general ban also conflicts with a required delayed influence.
        if kind == "influence":
            index[rel["source"], rel["target"]].add(
                (force, rel["delay"], rel["feedback"])
            )
        else:
            index[content_hash(rel)].add((force, "unspecified", "unspecified"))
    for claims in index.values():
        if any(
            f == "forbidden"
            and g in {"required", "optional"}
            and d in ("unspecified", e)
            and h in ("unspecified", i)
            for f, d, h in claims
            for g, e, i in claims
        ):
            issues.append("Prohibition conflicts with another claim")
    if not statements:
        issues.append("No claims located")
    return {"quantities": quantities, "statements": statements, "issues": issues}


def project(statement: dict) -> dict:
    """Map a single statement into the earlier positive-mechanism vocabulary.

    Keep the full record for permissions, prohibitions and unsupported effects.
    """
    r, force = statement["relation"], statement["force"]
    if r["type"] == "unclear" or force == "unclear":
        return UNKNOWN
    if force != "required":
        return {"kind": "no_requirement"}
    kind = r["type"]
    if kind == "influence":
        delayed = r["delay"] == "required"
        if r["feedback"] == "nonlinear" and not delayed:
            return UNKNOWN
        relation = "delayed_path" if delayed else "path"
        if r["feedback"] == "nonlinear":
            relation = "nonlinear_feedback_memory"
        return {"kind": relation, "driver": r["source"], "endpoint": r["target"]}
    if kind == "removal" and r["delay"] == "required":
        return {
            "kind": "delayed_removal",
            "driver": r["source"],
            "stock": r["stock"],
            "endpoint": r["rate"],
            "baseline": r["background"],
        }
    if kind == "storage" and r["transfer"] != "unspecified":
        return {
            "kind": "linked_storage"
            if r["transfer"] == "required"
            else "isolated_storage",
            "driver": r["supply"],
            "endpoint": r["level"],
            "area": r["area"],
            "threshold": r["threshold"],
        }
    if kind == "balance" and all(r[f] for f in ("transport", "production", "exchange")):
        return {"kind": "transport_source_exchange", "endpoint": r["stock"]}
    return UNKNOWN


def legacy(contract: dict, channels: dict) -> dict:
    """Abstain on conditions the old constructor cannot express."""
    choices = lang.clauses._choices(channels)
    out = {}
    for key, statement in contract["statements"].items():
        r = project(statement)
        roles = choices.get(r["kind"])
        if (
            contract["issues"]
            or statement["force"] == "forbidden"
            or roles is None
            or any(r[k] not in values for k, values in roles.items())
        ):
            r = UNKNOWN
        out[key] = {"relation": r}
    return out
