"""Bind a statement to tests before considering any fitted equation."""

from __future__ import annotations

from scripts.feedback_paths.public import Brief
from scripts.hypothesis_selection.readings import SEEDS
from scripts.joint_construction import requirements

from .clauses import statements

RELAY = {"hidden_relay", "negative_relay", "positive_relay"}
RESPONSE = {"adaptation", "opposition"}
TRIGGERS = {"shared_loss", "accumulation", "adaptation"}
ADDED = TRIGGERS | {"opposition"}
OPTIONAL = {f"driver_unspecified_{s}" for s in RESPONSE}


def identity(c: dict):
    return c["citation"], c["source"], c["target"], c["kind"]


def bind(brief: Brief, prior: dict, reading: dict) -> dict:
    """Augment checks. Preserve both the strict route and the weaker reading."""
    anchors = statements(brief)
    if anchors.keys() != reading.keys():
        raise ValueError("Changed statement roster")
    requirements.coverage(brief, prior)
    majority = {}
    unparsed = []
    for line, text in anchors.items():
        summary = reading[line]
        if summary["quote"] != text:
            raise ValueError("Incorrect citation")
        if len(summary["missing"]) >= 2:
            unparsed.append(line)
        for claim in summary["claims"]:
            c = claim | {"citation": line, "quote": text}
            _, s, t, k = identity(c)
            votes = c["seeds"]
            if (
                not set(votes) <= set(SEEDS)
                or len(set(votes)) != len(votes)
                or len(votes) < 2
                or len(c["spans"]) != len(votes)
                or not all(span and span in text for span in c["spans"])
                or k not in (ADDED | OPTIONAL | {"upstream"})
                or t not in brief.y
                or (
                    s != t if k in {"shared_loss", "accumulation"} else s not in brief.u
                )
                or identity(c) in majority
            ):
                raise ValueError("Invalid public vote")
            majority[identity(c)] = c
    claims = {identity(x): x for x in prior["claims"]}
    additions = {
        key: x for key, x in majority.items() if key not in claims and key[-1] in ADDED
    }
    complete = claims | additions
    optional = set()
    for (line, s, t, k), c in majority.items():
        if k not in OPTIONAL:
            continue
        base = k.removeprefix("driver_unspecified_")
        if (line, s, t, base) not in majority or not set(c["seeds"]) <= set(
            majority[line, s, t, base]["seeds"]
        ):
            raise ValueError("Missing parent decision")
        if (line, s, t, "upstream") in majority:
            raise ValueError("Inconsistent public majority")
        if any(
            x["kind"] == "exclusive_relay" and x["source"] == s and x["target"] == t
            for x in complete.values()
        ):
            continue
        optional.update((line, s, t, name) for name in RELAY)
    strict = list(complete.values())
    process = [c for key, c in complete.items() if key not in optional]
    retained = prior | {"claims": process, "missing": prior["missing"] + unparsed}
    coverage = requirements.coverage(brief, retained)
    # A supplementary role cannot fill a missing statement through an
    # incidental citation such as a driver description outside the task.
    return {
        "prior": prior["claims"],
        "strict": strict,
        "process": process,
        "additional": list(additions.values()),
        "assumptions": [c for key, c in complete.items() if key in optional],
        "coverage": coverage,
        "unparsed": unparsed,
        "triggers": sorted({c["kind"] for c in process if c["kind"] in TRIGGERS}),
    }


def needs(bound: dict, mode="process"):
    """The old structural search has no predicate for accumulation or opposition."""
    return tuple(
        sorted(
            {
                requirements.Need(c["kind"], c["source"], c["target"])
                for c in bound[mode]
                if c["kind"] not in ("accumulation", "opposition")
            }
        )
    )
