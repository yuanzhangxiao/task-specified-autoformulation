"""Translate controlled public prose and training column names into obligations.

This interpreter recognizes a limited language. It never reads a release ID,
reviewed mechanism profile, held-out event, or candidate equation. It raises
ValueError when a relation or its channel binding cannot be resolved.
"""

from __future__ import annotations

import re
from typing import TypedDict

from autoformalism.judging.hybrid import extract_public_requirements
from autoformalism.research import prompt_only_contract as pathways
from autoformalism.research.freeze_contract import CHANNEL, COMMON


class Store(TypedDict):
    """Quantities needed to convert a volumetric balance to a depth rate."""

    level: str
    inflow: str
    area: str
    threshold: str
    initial: str


class Balance(TypedDict):
    """One directed transfer with a distinct outlet on the receiving store."""

    source: Store
    sink: Store
    warning: str


class Thermal(TypedDict):
    """Measured drivers available for transport, exchange and generation."""

    target: str
    transport: str
    jacket: str
    reaction: str
    jacket_aux: str | None
    reaction_aux: str | None


_COLUMNS = {
    "targets": "targets",
    "external_inputs": "inputs",
    "auxiliaries": "auxiliaries",
    "fixed_covariates": "covariates",
}
_IDENTIFIER = r"[A-Za-z_][A-Za-z_0-9]*"
_TAG = rf"`({_IDENTIFIER})`"
_OPTIONAL_UNIT = re.compile(
    rf"^- ({_IDENTIFIER})\(t\): ([^\[\]\n]+?)(?: \[unit: ([^\]]+)\])?$", re.M
)
_MEMORY = re.compile(
    r"(?:an? )?(?:(?:external )?input[- ]driven memory|"
    r"memory driven by (?:the )?(?:external )?input) "
    r"(?:and its causal contribution to|contributing to|affecting|"
    r"that contributes to) (?:the )?(?:observed )?(?:output|target)",
    re.I,
)


def _roles(rows: list[dict]) -> dict[str, list[str]]:
    """Check only names and split identities, independent of signal values."""
    if not rows:
        raise ValueError("Missing training rows")
    seen = set()
    roles = {}
    for row in rows:
        event = row.get("trajectory_id")
        if (
            not isinstance(event, str)
            or not event.startswith("train_")
            or event in seen
        ):
            raise ValueError("Expected unique training event IDs")
        seen.add(event)
        if not all(isinstance(row.get(key), dict) for key in _COLUMNS.values()):
            raise ValueError("Expected normalized training channel roles")
        current = {name: list(row[key]) for name, key in _COLUMNS.items()}
        names = [name for group in current.values() for name in group]
        if len(set(names)) != len(names) or not all(
            isinstance(n, str) and re.fullmatch(_IDENTIFIER, n) for n in names
        ):
            raise ValueError("Invalid or overlapping training channel names")
        current = {key: sorted(group) for key, group in current.items()}
        if roles and current != roles:
            raise ValueError("Channel roles differ across training events")
        roles = current
    return roles


def _thermal(prompt: str, roles: dict, requirement: str) -> dict:
    """Bind a three-part temperature balance by descriptions and units."""
    descriptions, units = pathways._inventory(prompt, roles)
    use = pathways._USE.findall(prompt)
    if len(use) != 1 or COMMON not in prompt:
        raise ValueError("Unsupported input use or hidden preparation")
    term = re.fullmatch(
        r"a ([\w -]+?)[- ]temperature balance that distinguishes (.+)",
        requirement,
        re.I,
    )
    if not term:
        raise ValueError("Unsupported thermal balance")
    parts = re.split(r", (?:and )?", term[2].lower())
    if len(parts) != 3 or "reaction heat generation" not in parts:
        raise ValueError("Unresolved heat generation role")
    (inlet,) = _capture(r"^(\w+) transport$", "\n".join(parts))
    (coolant,) = _capture(r"^heat exchange with the (\w+)$", "\n".join(parts))
    if inlet == coolant:
        raise ValueError("Thermal transport and exchange need distinct roles")
    if len(roles["targets"]) != 1:
        raise ValueError("Expected one temperature target")
    (target,) = roles["targets"]
    if (
        descriptions[target].lower() != f"{term[1].lower()} temperature target"
        or units[target] != "K"
    ):
        raise ValueError("Temperature target or unit differs from the requirement")

    def driver(label: str) -> str:
        hits = [
            n
            for n in roles["external_inputs"]
            if descriptions[n].lower() == f"{label} input"
        ]
        if len(hits) != 1:
            raise ValueError(f"Expected one unambiguous {label}")
        return hits[0]

    aux = {descriptions[n].lower(): n for n in roles["auxiliaries"]}
    thermal = Thermal(
        target=target,
        transport=driver(f"{inlet} temperature"),
        jacket=driver(f"{coolant}-{inlet} temperature"),
        reaction=driver(f"{inlet} concentration"),
        jacket_aux=aux.get(f"{coolant} temperature"),
        reaction_aux=aux.get("reactant concentration"),
    )
    if set(descriptions) != set(thermal.values()) - {None}:
        raise ValueError("Unresolved thermal channel")
    for key, name in thermal.items():
        reference = thermal["reaction"] if key.startswith("reaction") else target
        if name and units[name] != units[reference]:
            raise ValueError("Inconsistent thermal role units")
    if units[thermal["reaction"]] == units[target]:
        raise ValueError("Concentration cannot have temperature units")
    # The shared structure checker consumes canonical role descriptions.
    # Preserve the source strings as evidence and map by the bound roles so
    # changing the nouns in a prompt cannot silently lose a valid pathway.
    normalized = dict(descriptions)
    normalized[thermal["transport"]] = "feed temperature input"
    normalized[thermal["jacket"]] = "jacket-feed temperature input"
    normalized[thermal["reaction"]] = "feed concentration input"
    if thermal["jacket_aux"]:
        normalized[thermal["jacket_aux"]] = "jacket temperature"
    return roles | {
        "mode": "scalar",
        "thermal": thermal,
        "balance": None,
        "public_descriptions": descriptions,
        "descriptions": normalized,
        "units": units,
        "required_inputs": list(roles["external_inputs"]),
        "input_evidence": use[0],
        "required_paths": [],
        "directions": [],
        "requirements": [{"id": "balance_1", "text": requirement}],
        "target_domains": {target: "positive"},
        "domain_evidence": {target: "Assume positive absolute temperature in kelvin"},
        "initialization_mode": "common_hidden_preparation",
        "assumptions": [
            "Use each declared external input. The prompt does not prescribe "
            "a direct temperature term for each input.",
            f"Use {inlet} temperature to represent transport, a {coolant} temperature "
            "or its input for exchange, and a concentration for reaction. "
            "Physical attribution requires separate evidence.",
        ],
    }


def _capture(pattern: str, text: str) -> tuple[str, ...]:
    """Read one clause, rejecting multiple competing declarations."""
    hits = list(re.finditer(pattern, text, re.I | re.M))
    if len(hits) != 1:
        raise ValueError(f"Unresolved balance clause {pattern}")
    return hits[0].groups()


def _balance(prompt: str, roles: dict) -> dict:
    """Resolve tagged measurements at the two ends of a directed link."""
    text = " ".join(prompt.split())
    (block,) = _capture(r"^## [A-Z]\. Required mechanisms\s+((?:[^\n]+\n)+)", prompt)
    statements = [" ".join(s.split()) for s in re.split(r"(?m)^- ", block) if s]
    section = "\n".join(statements)
    start, end = _capture(r"what leaves (\w+) enters (\w+)", section)
    rules = [
        rf"Represent accumulation in both physical \w+ and causal {start} memory\.",
        rf"Represent one internal volumetric transfer: what leaves {start} "
        rf"enters {end}, with the appropriate area conversion if states are depths\.",
        rf"Represent threshold-dependent overflow and the {end} discharge\.",
        r"Preserve water balance, nonnegative stored water, and no artificial "
        r"source or sink between \w+ under the stated assumptions\.",
    ]
    if len(statements) != len(rules) or not all(
        any(re.fullmatch(rule, s, re.I) for s in statements) for rule in rules
    ):
        raise ValueError("Unsupported conservation requirements")
    if (
        start.casefold().removesuffix("stream") == end.casefold().removesuffix("stream")
        or len(
            re.findall(r"leaves \w+ enters \w+|transfer from \w+ to \w+", text, re.I)
        )
        != 1
        or re.search(r"\b(no|without) (internal |volumetric )*transfer\b", text, re.I)
        or "are linearly interpolated between samples" not in text
        or "negligible travel time and storage" not in text
        or "does not submerge either overflow structure" not in text
    ):
        raise ValueError("Unresolved transfer direction or interpolation")
    (input_evidence,) = _capture(r"(Measured runoff enters each \w+\.)", text)
    (target,) = _capture(
        rf"sole prediction target is {end} water depth {_TAG}, in metres", text
    )
    inputs = _capture(
        rf"external inputs {_TAG} and {_TAG} are measured volumetric runoff "
        r"in cubic metres per minute",
        text,
    )
    areas = _capture(
        rf"constant horizontal water-surface areas {_TAG} and {_TAG} \(square metres\)",
        text,
    )
    limits = _capture(
        rf"crest heights {_TAG} and {_TAG} above their respective "
        r"\w+ floors \(metres\)",
        text,
    )
    (initial,) = _capture(
        rf"{_TAG}, a measured {start} depth at the initial instant", text
    )
    (warning,) = _capture(
        rf"{end} warning level is the supplied covariate {_TAG}", text
    )
    columns = [target, *inputs, *areas, *limits, initial, warning]
    if (
        roles["targets"] != [target]
        or roles["auxiliaries"]
        or roles["external_inputs"] != sorted(inputs)
        or roles["fixed_covariates"] != sorted([*areas, *limits, initial, warning])
        or sorted(re.findall(_TAG, text)) != sorted(columns)
    ):
        raise ValueError("Tagged balance roles differ from training")

    # The paired lists give no explicit ordering. Require a unique location
    # tag on each name instead of assuming that the first element is upstream.
    def at(pair: tuple[str, ...], position: str) -> str:
        tags = {position.lower(), position.lower().removesuffix("stream")}
        hits = [name for name in pair if name.lower().split("_")[-1] in tags]
        if len(hits) != 1:
            raise ValueError(f"Ambiguous location of {position} measurement")
        return hits[0]

    level = target.rpartition("_")[0] + "_" + initial.split("_")[-1]
    if level in columns or level.startswith("_"):
        level = "stored_depth"
    if level in columns:
        raise ValueError("Derived store name collides with a public channel")
    source = Store(
        level=level,
        inflow=at(inputs, start),
        area=at(areas, start),
        threshold=at(limits, start),
        initial=initial,
    )
    sink = Store(
        level=target,
        inflow=at(inputs, end),
        area=at(areas, end),
        threshold=at(limits, end),
        initial=target,
    )
    balance = Balance(source=source, sink=sink, warning=warning)
    descriptions = {
        target: f"{end} water depth",
        initial: f"initial {start} depth",
        warning: f"{end} warning level",
    }
    for store, location in ((source, start), (sink, end)):
        descriptions[store["inflow"]] = f"{location} volumetric runoff"
        descriptions[store["area"]] = f"{location} horizontal water-surface area"
        descriptions[store["threshold"]] = f"{location} crest height"
    return roles | {
        "mode": "transfer",
        "thermal": None,
        "balance": balance,
        "descriptions": descriptions,
        "units": {
            n: "m^3 min^-1" if n in inputs else "m^2" if n in areas else "m"
            for n in columns
        },
        "required_inputs": [source["inflow"], sink["inflow"]],
        "input_evidence": input_evidence,
        "required_paths": [],
        "directions": [],
        "requirements": [
            {"id": f"balance_{i}", "text": s} for i, s in enumerate(statements, 1)
        ],
        "target_domains": {target: "nonnegative"},
        "domain_evidence": {target: "Nonnegative stored water and positive area"},
        "initialization_mode": "observed_initial",
        "assumptions": [
            "Location suffixes on the measurements identify the two stores.",
            "Use initial observations and conserve volume across the directed link.",
        ],
    }


def _input_memory(prompt: str, roles: dict, requirement: str) -> dict:
    """Resolve a role-only memory clause with a unique input and output."""
    descriptions, units = pathways._inventory(prompt, roles, channel=_OPTIONAL_UNIT)
    use = pathways._USE.findall(prompt)
    if len(roles["external_inputs"]) != 1 or len(roles["targets"]) != 1:
        raise ValueError("Ambiguous input or output of the required memory")
    if len(use) != 1 or not (
        COMMON in prompt
        or re.search(
            r"Unobserved initial quantities are shared across runs[.;]", prompt, re.I
        )
    ):
        raise ValueError("Unresolved memory input or hidden preparation")
    (x,) = roles["external_inputs"]
    (y,) = roles["targets"]
    if not re.search(r"\b(output|target)\b", descriptions[y], re.I):
        raise ValueError("Unresolved output role")
    bound = bool(re.search(r"\bnon[- ]?negative\b", descriptions[y], re.I))
    return roles | {
        "mode": "system",
        "balance": None,
        "thermal": None,
        "descriptions": descriptions,
        "units": units,
        "required_inputs": [x],
        "input_evidence": use[0],
        "requirements": [{"id": "path_1", "text": requirement}],
        "required_paths": [
            {
                "requirement_id": "path_1",
                "source": x,
                "target": y,
                "kind": "delayed_path",
            }
        ],
        "directions": [],
        "target_domains": {y: "nonnegative" if bound else "unspecified"},
        "domain_evidence": {y: descriptions[y]},
        "initialization_mode": "common_hidden_preparation",
        "assumptions": [
            "Require a separate differential intermediate on the input-to-output path.",
            "Share each latent initial value and leave the response sign free.",
            "Unknown units cannot establish that two quantities have the same units.",
        ],
    }


def interpret(prompt: str, rows: list[dict]) -> dict:
    """Read the supported public relations using only training column names."""
    roles = _roles(rows)
    if re.search(r"^## [A-Z]\. Required mechanisms", prompt, re.M):
        return _balance(prompt, roles)
    fixed = roles.pop("fixed_covariates")
    if fixed or prompt.count("following task-required") != 1:
        raise ValueError("Unresolved public mechanism section or fixed covariates")
    requirements = extract_public_requirements(prompt).requirements
    memory = len(requirements) == 1 and _MEMORY.fullmatch(requirements[0].text)
    channel = _OPTIONAL_UNIT if memory else CHANNEL
    names = [name for name, _, _ in channel.findall(prompt)]
    if set(names) != {n for group in roles.values() for n in group}:
        if {name for name, _, _ in _OPTIONAL_UNIT.findall(prompt)} == {
            n for group in roles.values() for n in group
        }:
            raise ValueError("Unsupported requirement with missing channel units")
        raise ValueError("Training channels and public prompt differ")
    roles = {k: sorted(v, key=names.index) for k, v in roles.items()}
    if memory:
        result = _input_memory(prompt, roles, requirements[0].text)
    elif len(requirements) == 1 and "balance" in requirements[0].text:
        result = _thermal(prompt, roles, requirements[0].text)
    else:
        # In pathway prose a bare identifier can also be an ordinary noun
        # modifying a different quantity. Require explicit symbol references.
        if any(
            re.search(rf"\b{name}\b(?!\(t\))", requirement.text)
            for name in names
            for requirement in requirements
        ):
            raise ValueError("Ambiguous bare channel name in pathway text")
        result = pathways.parse_contract(prompt, roles) | {
            "balance": None,
            "thermal": None,
        }
    return result | {"fixed_covariates": fixed}
