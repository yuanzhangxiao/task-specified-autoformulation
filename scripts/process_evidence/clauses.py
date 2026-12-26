"""Translate one public statement at a time into typed, cited graph properties."""

from __future__ import annotations

import json
from collections import defaultdict

from jsonschema import Draft202012Validator, ValidationError

from scripts.feedback_paths.campaign import _unique
from scripts.feedback_paths.public import Brief
from scripts.feedback_paths.questions import INTRO, TEXT, _enum, _obj
from scripts.hypothesis_selection.readings import SEEDS, lines
from scripts.joint_construction.requirements import coverage

INSTRUCTION = """
Read the one quoted requirement. Report facts stated there, even if an
internal quantity has no alias. Work separately for each measured output y.
Do not use prior scientific knowledge or invent a necessary connection.

internal: copy a short, exact continuous phrase naming the relevant
internal variable from the statement, or "none" if no such variable
is described. A hidden physical quantity can be named in the sentence
without appearing among the measured variables.

process: focus on a process that changes y. Specify its effect on y and
the effect of THAT SAME process on the internal variable. A quantity
being used up, removed or consumed is a loss. Choose 'unknown' for an
effect that is not stated. If two variables both decline but for
different reasons, do not count two losses from one process. Also say
whether the process changing y explicitly depends on the internal
variable. Treat a dependence without a given formula as a dependence.
Example logic: when use of P depends on W and that use also drains W,
one process removes both P and W. If W only controls use of P, the
effect of this process on W is unknown.

accumulation: yes only if the internal variable is said to accumulate
or integrate over time. Changing over time alone is insufficient.
For each supplied u, identify what is required of its effect on y.
return: yes only for recovery toward the earlier y while a change in u
is maintained. Recovery after switching u off does not suffice.
opposition: yes only when an internal contribution is explicitly said to
counteract the effect of u on y.
upstream: yes only if the statement explicitly requires that u drive
an internal variable before the effect reaches y. Opposition to u does
not by itself say that u drives that variable. A return alone does not
specify whether the internal response is driven by y or u.
Choose no when the property is unstated. Answer each part independently.
"""


def statements(brief: Brief) -> dict[str, str]:
    """Reuse the registered document format. An unparsed document has no votes."""
    section = coverage(brief, {"claims": [], "missing": [], "uncovered": {}})
    anchors = lines(brief)
    return {k: anchors[k] for k in section["unbound"]}


def packet(aliases: dict[str, str], clause: str) -> dict:
    """Ask only about one statement and the roles, never fit results."""
    ys = [k for k in aliases if k.startswith("y")]
    us = [k for k in aliases if k.startswith("u")]
    if not ys or not clause.strip() or len(ys) + len(us) != len(aliases):
        raise ValueError("Expected role aliases and a public statement")
    effect = _enum("gain", "loss", "unknown")
    binary = _enum("yes", "no")
    item = _obj(
        internal=TEXT,
        process=_obj(output=effect, internal=effect, depends_on_internal=binary),
        accumulation=binary,
        supplied=_obj(
            **dict.fromkeys(
                us, _obj(opposition=binary, upstream=binary, **{"return": binary})
            )
        ),
    )
    payload = {"aliases": aliases, "statement": clause}
    return {
        "messages": [
            {"role": "system", "content": INTRO + INSTRUCTION},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "schema": _obj(**dict.fromkeys(ys, item)),
    }


def decode(raw: dict, question: dict) -> dict:
    """Never execute, interpolate into source, or silently fix a fabricated name."""
    if raw["finish"] != "stop":
        return {"status": "unfinished"}
    answer = raw["content"]
    if not isinstance(answer, str) or len(answer) > 16000:
        return {"status": "bad_size"}
    try:
        parsed = json.loads(answer, object_pairs_hook=_unique)
        Draft202012Validator(question["schema"]).validate(parsed)
    except (ValueError, ValidationError, RecursionError):
        return {"status": "invalid"}
    return {"status": "parsed", "answer": parsed}


def properties(item: dict, target: str):
    """Joint claims require joint evidence within each ballot."""
    proc = item["process"]
    if (
        proc["output"] == proc["internal"] == "loss"
        and proc["depends_on_internal"] == "yes"
    ):
        yield "shared_loss", target
    if item["accumulation"] == "yes":
        yield "accumulation", target
    for driver, relation in item["supplied"].items():
        if relation["upstream"] == "yes":
            yield "upstream", driver
        for name, key in (("return", "adaptation"), ("opposition", "opposition")):
            if relation[name] == "yes":
                yield key, driver
                if relation["upstream"] == "no":
                    yield "driver_unspecified_" + key, driver


def agree(clause: str, rows: list[dict]) -> dict:
    """One seed, one vote per property. Unsupported names cannot ground claims."""
    if sorted(x["seed"] for x in rows) != sorted(SEEDS):
        raise ValueError("Expected exactly the registered public votes")
    votes = defaultdict(dict)
    ungrounded = []
    missing = []
    for rec in rows:
        seed = rec["seed"]
        if rec["status"] != "parsed":
            missing.append(seed)
            continue
        for target, item in rec["answer"].items():
            name = item["internal"].strip()
            facts = list(properties(item, target))
            if not name or name.casefold() == "none" or name not in clause:
                if facts:
                    ungrounded.append([seed, target])
                continue
            for kind, s in facts:
                votes[kind, s, target][seed] = name

    def collect(majority: bool):
        return [
            {
                "kind": k,
                "source": s,
                "target": t,
                "seeds": sorted(v),
                "spans": [v[seed] for seed in sorted(v)],
            }
            for (k, s, t), v in sorted(votes.items())
            if (len(v) >= 2) == majority
        ]

    return {
        "quote": clause,
        "claims": collect(True),
        "minority": collect(False),
        "ungrounded": sorted(ungrounded),
        "missing": sorted(missing),
    }
