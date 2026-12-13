"""Bind public requirements before choosing a model.

This is a small grammar over channel roles. It consumes no task IDs, examples,
review labels, measurements or fitted models. Missing roles and non-unique
bindings are reported. A requirement to use an input never creates an edge.
"""

from __future__ import annotations

import re
from itertools import product

from autoformalism.research import common_prompt, freeze_contract
from autoformalism.research import prompt_only_contract as paths
from autoformalism.research import public_interpretation as language

_SYMBOL = re.compile(r"\b(\w+)\(t\)")
_STOCK = re.compile(r"\b(primary|stored|stock|storage)\b", re.I)
_RATE = re.compile(r"\b(removal|disposal|loss)[- ]rate\b", re.I)
_BASE = re.compile(r"\b(baseline|independent contribution)\b", re.I)
_SINK = re.compile(r"\b(removal|disposal)\b", re.I)


def _one(options: list, role: str):
    if len(options) != 1:
        raise ValueError(f"Expected one {role}, found {len(options)}")
    return options[0]


def _path(text: str, roles: dict, desc: dict) -> dict:
    """Resolve a named relation, explicit symbols, or unique typed endpoints."""
    inputs, targets = roles["external_inputs"], roles["targets"]
    names = set(_SYMBOL.findall(text))
    if names - set(inputs + targets):
        raise ValueError("Unbound symbol in external path")
    named = freeze_contract._paths(
        [{"id": "clause", "text": text}], roles | {"descriptions": desc}
    )
    if named:
        driver, endpoint = named[0]["source"], named[0]["target"]
    elif names:
        driver = _one(sorted(names.intersection(inputs)), "explicit input")
        endpoint = _one(sorted(names.intersection(targets)), "explicit target")
        if text.index(driver + "(t)") > text.index(endpoint + "(t)"):
            raise ValueError("Cannot establish the source of the relation")
    elif re.search(r"\binput\b", text, re.I) and re.search(
        r"\b(target|output)\b", text, re.I
    ):
        driver, endpoint = _one(inputs, "input"), _one(targets, "target")
    else:
        raise ValueError("Unidentified path endpoints")
    return {
        "kind": "delayed_path" if re.search("delay|memory", text, re.I) else "path",
        "driver": driver,
        "endpoint": endpoint,
        "baseline": "none",
        "stock": "none",
    }


def _removal(text: str, roles: dict, desc: dict) -> dict:
    """Find distinct regulator, stock and loss roles. Keep hidden outputs hidden."""
    targets = roles["targets"]
    refs = set(_SYMBOL.findall(text))
    measured = [n for n in targets if _RATE.search(desc[n])]
    stocks = [n for n in targets if n not in measured and _STOCK.search(desc[n])]
    baselines = [n for n in roles["auxiliaries"] if _BASE.search(desc[n])]
    if not re.search("delay|memory", text, re.I) or refs & set(
        roles["external_inputs"] + roles["auxiliaries"]
    ):
        raise ValueError("Unsupported removal timing or channel reference")
    if named := refs - desc.keys():
        symbol = _one(sorted(named), "unmeasured removal")
        if measured or not _SINK.search(text.split(symbol + "(t)")[0]):
            raise ValueError("Conflicting or unidentified removal endpoint")
    if not baselines:
        raise language.Unsupported("No baseline for the current additive loss family")
    phrase = re.search(r"\bthrough which (.+?) regulates\b", text, re.I)
    if phrase:
        drivers = [freeze_contract._resolve(phrase[1], targets, desc)]
    else:
        drivers = sorted((refs & set(targets)) - set(measured))
    choices = [
        {
            "kind": "delayed_removal",
            "driver": x,
            "endpoint": y,
            "stock": s,
            "baseline": b,
        }
        for x, y, s, b in product(drivers, measured or ["latent"], stocks, baselines)
        if x in targets and len({x, y, s}) == 3 and (refs & desc.keys()) <= {x, y}
    ]
    return _one(choices, "regulator, removal, stock and baseline binding")


def _geometry(prompt: str, roles: dict) -> dict:
    """Local inflow is a text relation. Geometry requires a unique location tag."""
    text = " ".join(prompt.split())
    if not all(
        re.search(pattern, text, re.I)
        for pattern in [
            r"\b(disconnected|isolated)\b",
            r"\b(do not|no|without)\b[^.]*\btransfer\b",
            r"\bthreshold\b",
            r"\b(nonnegative|non-negative)\b",
            r"\binitial (reading|level|value|observation)\b"
            r"[^.]*(available|given|supplied)",
        ]
    ) or re.search(
        r"\b(include|represent|require|model) (?:an? )?(?:\w+ )?transfer\b", text, re.I
    ):
        raise language.Unsupported("Unresolved local balance or initial conditions")
    level = _one(roles["targets"], "observed stock")
    tagged = re.findall(r"\bpredict\b[^.]*? from [^.]*", text, re.I)
    statement = _one(tagged, "local prediction statement")
    before, after = re.split(" from ", statement, maxsplit=1, flags=re.I)
    if f"`{level}`" not in before or not re.search(r"\blocal\b", after, re.I):
        raise ValueError("No explicit local input")
    inputs = roles["external_inputs"]
    inlet = _one([n for n in inputs if f"`{n}`" in after], "local inlet")
    for other in set(inputs) - {inlet}:
        if not any(
            re.search(r"\b(disconnected|isolated)\b", sentence, re.I)
            and f"`{other}`" in sentence
            for sentence in text.split(".")
        ):
            raise ValueError("Other input is not explicitly isolated")
    tags = set(level.lower().split("_")) & set(inlet.lower().split("_"))
    fixed = roles["fixed_covariates"]

    def local(names: set[str]) -> str:
        return _one(
            [
                key
                for key in fixed
                if tags & set(key.lower().split("_"))
                and names & set(key.lower().split("_"))
            ],
            "local " + "/".join(sorted(names)),
        )

    return {
        "inputs": {n: "required" if n == inlet else "forbidden" for n in inputs},
        "initialization": "observed",
        "m1": {
            "kind": "isolated_storage",
            "driver": inlet,
            "endpoint": level,
            "area": local({"area"}),
            "threshold": local({"threshold", "crest"}),
            "stock": "none",
            "baseline": "none",
        },
    }


def bind(prompt: str, rows: list[dict]) -> dict:
    """Resolve policy and one relation per clause. Preserve unspecified edges."""
    roles = common_prompt._roles(rows)
    if roles["fixed_covariates"]:
        return _geometry(prompt, roles)
    desc, _ = paths._inventory(
        prompt,
        {k: v for k, v in roles.items() if k != "fixed_covariates"},
        channel=common_prompt._OPTIONAL_UNIT,
    )
    _one(paths._USE.findall(prompt), "external use directive")
    if re.search(
        r"\b(do not use|must not use|ignore|omit|exclude)\b[^.\n]*(?:input|\(t\))",
        prompt,
        re.I,
    ):
        raise ValueError("Conflicting or restricted input instructions")
    common = re.search(r"same reproducible|shared across runs", prompt, re.I)
    answer = {
        "inputs": dict.fromkeys(roles["external_inputs"], "required"),
        "initialization": "common_hidden" if common else "causal",
    }
    for i, text in enumerate(language.clauses(prompt), 1):
        if re.search(r"\b(nonlinear feedback|balance)\b", text, re.I):
            raise language.Unsupported("Additional feedback or balance roles required")
        parse = _removal if _SINK.search(text) else _path
        answer[f"m{i}"] = parse(text, roles, desc)
    return answer


def interpret(prompt: str, rows: list[dict]) -> tuple[dict, dict]:
    """Use the same checks as the LLM. Distinguish obligations from assumptions."""
    answer = bind(prompt, rows)
    contract = language.compile_reply(prompt, rows, answer)
    assumptions = []
    if contract.get("isolated_store"):
        assumptions.append("Shared identifier tokens denote the same location.")
    for relation in answer.values():
        if isinstance(relation, dict) and relation.get("kind") == "delayed_removal":
            assumptions.append(
                "Test the indicated baseline as an additive term. The auxiliary "
                "is optional. The formula is a construction hypothesis."
            )
    if assumptions:
        contract["assumptions"].extend(assumptions)
    return answer, contract
