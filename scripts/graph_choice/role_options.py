"""A conservative graph search when a positive schedule reference has no unique input.

The public prompt and each implication are kept separate. Temporary projections
only feed the pre-existing grammar. Validate every binding against the original
statement and require the combined obligations to match their conjunction.
"""

from __future__ import annotations

import re

from autoformalism.research import common_prompt, freeze_contract, role_constraints
from autoformalism.research import prompt_only_contract as paths
from autoformalism.research import public_interpretation as language
from scripts.closed_response import structure
from scripts.graph_release import topology

# Only unqualified, affirmative, external-schedule contributions. A missing
# named symbol, a negative relation or a missing target is never guessed.
_PATH = re.compile(
    r"a causal pathway through which (?P<subject>[A-Za-z][A-Za-z -]{0,120})"
    r" contributes? to (?P<target>[^,;:.]+)",
    re.I,
)
_SCHEDULE = re.compile(
    r"\b(input|schedule|timing|onset|dose|duration|amplitude|magnitude|forcing|"
    r"pulse|command|drive|stimulus|excitation|amount|intensity|frequency|period|size|strength)\b$",
    re.I,
)
_UNSAFE = re.compile(
    r"\b(no|not|cannot|never|only|except|excluding|excludes?|without|rather|instead|neither|nor|"
    r"either|or|absent|unknown|forbidden|optional|required if|must|may|unless|jointly|"
    r"interacts?|indirectly|directly|direct|inhib\w*|suppress\w*|decreas\w*|increas\w*|"
    r"sign|negative|positive|state|latent|unobserved|output|hidden|auxiliary|"
    r"delay\w*|memory|feedback|removal|disposal|balance)\b",
    re.I,
)
_RESTRICTION = re.compile(
    r"\b(?:forbid\w*|prohibit\w*|exclude\w*|disallow\w*|omit|ignore|never|cannot|"
    r"must not|do not|does not|shall not|can not|may not|only(?=[^.\n;]*\(t\)))\b"
    r"[^.\n;]*"
    r"(?:\b(?:inputs?|external|edge|pathway|effect|drive|forcing|influence|dependency)\b|\(t\))",
    re.I,
)


def _clauses(contract: dict) -> set[tuple]:
    required, blocked = topology.public_clauses(contract)
    if blocked:
        raise ValueError("Restricted paths are outside this operation")
    return {tuple(sorted(tuple(f) for f in clause)) for clause in required}


def _locate(text: str, rows: list[dict]) -> tuple[int, str, re.Match, str]:
    roles = common_prompt._roles(rows)
    if roles["fixed_covariates"] or not 1 <= len(roles["external_inputs"]) <= 3:
        raise ValueError("Need a bounded external-input inventory")
    desc, _ = paths._inventory(
        text,
        {k: v for k, v in roles.items() if k != "fixed_covariates"},
        channel=common_prompt._OPTIONAL_UNIT,
    )
    resolve = freeze_contract._resolve
    found = []
    for index, clause in enumerate(language.clauses(text), 1):
        m = _PATH.fullmatch(clause)
        if not m or not _SCHEDULE.search(m["subject"]) or _UNSAFE.search(clause):
            continue
        subject = m["subject"]
        if resolve(subject, list(desc), desc) or any(
            re.search(rf"(?<!\w){re.escape(x)}(?!\w)", subject) for x in desc
        ):
            continue
        target = resolve(m["target"], roles["targets"], desc)
        if target and text.count(clause) == 1:
            found.append((index, clause, m, target))
    if len(found) != 1 or _RESTRICTION.search(text):
        raise ValueError("No single unbound positive schedule reference")
    return found[0]


def hypotheses(text: str, rows: list[dict]) -> dict:
    """Compile the conjunction. A failure of any reading rejects the expansion."""
    index, clause, match, target = _locate(text, rows)
    drivers = sorted(rows[0]["inputs"])
    slot = f"m{index}"
    prefix, suffix = clause[: match.start("subject")], clause[match.end("subject") :]
    edits = [prefix + name + "(t)" + suffix for name in drivers]
    expected = set()
    evidence = []
    others = None
    for name, variant in zip(drivers, edits, strict=True):
        # Resolve the other clauses using the existing language, then compile
        # this interpretation using the unmodified prompt and original scope.
        answer = role_constraints.bind(text.replace(clause, variant), rows)
        record = language.compile_reply(text, rows, answer)
        fixed = {k: v for k, v in answer.items() if k != slot}
        if others is not None and fixed != others:
            raise ValueError("Other roles are not invariant")
        others = fixed
        item = answer[slot]
        if (item["kind"], item["driver"], item["endpoint"]) != ("path", name, target):
            raise ValueError("The input hypothesis changed a role")
        evidence.append(item)
        expected |= _clauses(record)
    projected = text.replace(clause, ".\n- ".join(edits))
    all_roles, check = role_constraints.interpret(projected, rows)
    expected_items = (
        [others[f"m{i}"] for i in range(1, index)]
        + evidence
        + [others[f"m{i}"] for i in range(index + 1, len(language.clauses(text)) + 1)]
    )
    if (
        len(language.clauses(projected)) != len(expected_items)
        or [all_roles[f"m{i}"] for i in range(1, len(expected_items) + 1)]
        != expected_items
        or _clauses(check) != expected
        or check["target_domains"] != record["target_domains"]
    ):
        raise ValueError("Combined role obligations differ")
    return {
        "projected": projected,
        "binding": {
            "clause": clause,
            "interpretations": evidence,
            "scope": "conditional on a declared external source",
            "semantic_status": "unresolved",
        },
        "obligations": sorted([[list(f) for f in group] for group in expected]),
        "domains": check["target_domains"],
    }


def proposal(text: str, rows: list[dict]) -> dict | None:
    """Restrict the experiment to an admissible existing family and roles."""
    try:
        v = hypotheses(text, rows)
    except ValueError:
        return None
    c = structure.contracts(v["projected"], rows)
    if (
        c["status"] != "ready"
        or c["forbidden"]
        or c["domains"] != v["domains"]
        or sorted({tuple(tuple(f) for f in group) for group in c["clauses"]})
        != [tuple(tuple(f) for f in group) for group in v["obligations"]]
    ):
        return None
    return v | {"contract": c}
