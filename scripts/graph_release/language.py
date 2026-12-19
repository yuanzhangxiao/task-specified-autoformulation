"""An explicit, loss-intolerant portable interface for forced ODE discovery.

The old prose interface is separate. Never retry a failed portable reading in
another parser and thereby silently drop a constraint. No generated expressions,
model names or fitted constants may be supplied as instructions.
"""

from __future__ import annotations

import math
import re
from graphlib import CycleError, TopologicalSorter

from autoformalism.research.trajectory_function_fitting import _rows

from .topology import Fact

ID = r"[A-Za-z][A-Za-z0-9_]{0,47}"
NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
HEADER = rf"(?i:predict|forecast)\s+({ID}(?:\s*(?:,|\band\b)\s*{ID})*)"


class Unsupported(ValueError):
    """An interpretation problem rather than a negative scientific result."""


def portable(text: str) -> bool:
    return bool(re.match(r"(?i)^\s*(?:predict|forecast)\b", text))


def interpret(text: str, train: list[dict]) -> dict:
    """Every nonblank sentence has to be parsed. Nothing is silently discarded."""
    rows = _rows(train, "train")
    head = rows[0]
    targets = set(head.targets)
    known = set(head.inputs) | set(head.auxiliaries) | set(head.covariates)
    if (
        not targets
        or len(known) > 12
        or len(targets) > 6
        or not all(
            re.fullmatch(ID, s)
            and s.lower() not in {"or", "and", "t"}
            and not s.startswith("af_")
            for s in targets | known
        )
    ):
        raise Unsupported("Unsupported size, reserved or invalid channel name")
    if not text.strip() or len(text) > 16384:
        raise Unsupported("Empty or oversized specification")
    lines = [
        s.strip().removesuffix(".")
        for s in re.split(r"\.\s+|\n+", text.strip())
        if s.strip()
    ]
    title = re.fullmatch(HEADER, lines[0]) if lines else None
    if title is None:
        raise Unsupported("Begin with the list of outputs to predict")
    outputs = re.split(r"\s*(?:,|\band\b)\s*", title[1])
    if set(outputs) != targets or len(outputs) != len(targets):
        raise Unsupported("The declared targets differ from the training schema")
    domains, noise, errors = {}, {}, {}
    clauses = []
    excluded = []
    parents = {n: set() for n in sorted(targets)}
    starts = False
    for i, line in enumerate(lines[1:], start=2):
        if re.fullmatch(
            r"(?i:use (?:the )?(?:measured|observed) initial (?:values|conditions))",
            line,
        ):
            starts = True
            continue
        sign = re.fullmatch(
            rf"({ID}) (?i:must (?:remain|stay|be)) "
            r"(?i:(nonnegative|positive|unrestricted))",
            line,
        )
        if sign and sign[1] in targets and sign[1] not in domains:
            domains[sign[1]] = sign[2].lower()
            continue
        level = re.fullmatch(
            rf"(?i:(Gaussian SD|error bound)) (?i:for) ({ID})\s*=\s*({NUMBER})", line
        )
        if level and level[2] in targets:
            value = float(level[3])
            group = noise if level[1].lower() == "gaussian sd" else errors
            if (
                level[2] in group
                or not math.isfinite(value)
                or value < 0
                or (group is noise and not 1e-12 <= value <= 1e12)
            ):
                raise Unsupported(
                    f"Invalid or duplicate error contract at sentence {i}"
                )
            group[level[2]] = value
            continue
        link = re.fullmatch(
            rf"({ID}(?: (?i:or) {ID})*) (?i:(must not|cannot|must)) "
            rf"(?i:influence|affect) ({ID})"
            r"( (?i:through (?:a )?(?:hidden state|memory)))?",
            line,
        )
        if link and link[3] in targets:
            args = re.split(" (?i:or) ", link[1])
            y = link[3]
            if (
                len(args) != len(set(args))
                or not set(args) <= known | targets
                or y in args
            ):
                raise Unsupported(f"Unknown or repeated source at sentence {i}")
            if link[2].lower() != "must":
                if len(args) != 1 or link[4]:
                    raise Unsupported(
                        "Only explicit single-source prohibitions supported"
                    )
                excluded.extend([Fact(args[0], y), Fact(args[0], y, "initial")])
                continue
            for s in args:
                if s in targets:
                    parents[y].add(s)
            kind = "delayed_path" if link[4] else "path"
            clauses.append(sorted(Fact(s, y, kind) for s in args))
            continue
        raise Unsupported(f"Unresolved sentence {i}")
    if not starts:
        raise Unsupported("Measured initial conditions must be supplied explicitly")
    if (noise and errors) or ((noise or errors) and set(noise | errors) != targets):
        raise Unsupported("Give one consistent error contract for every target or none")
    try:
        order = list(
            TopologicalSorter({k: sorted(v) for k, v in parents.items()}).static_order()
        )
    except CycleError as exc:
        raise Unsupported("A cyclic target dependency needs a coupled solver") from exc
    return {
        "targets": order,
        "inputs": sorted(head.inputs),
        "covariates": sorted(head.covariates),
        "auxiliaries": sorted(head.auxiliaries),
        "domains": domains,
        "parents": {k: sorted(v) for k, v in parents.items()},
        "required": clauses,
        "excluded": sorted(set(excluded)),
        "independent_gaussian_sd": noise,
        "error_bounds": errors,
        "starts": "observed_target_and_known_signals",
        "preparation": "shared causal maps",
    }
