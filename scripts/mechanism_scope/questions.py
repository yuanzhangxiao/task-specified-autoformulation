"""Ask whether one property is obligatory, prohibited, permitted or unstated."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass

from scripts.feedback_paths.questions import INTRO, TEXT, _enum, _obj
from scripts.hypothesis_selection.readings import SEEDS

LOCAL = {
    "shared_loss": (
        "A single process removes {t} at a rate depending on an internal quantity AND "
        "that very same process consumes that quantity. Regulating loss alone does "
        "not imply joint consumption."
    ),
    "accumulation": (
        "An internal quantity influencing {t} accumulates or integrates something "
        "over time. Merely changing over time, or accumulation of {t} itself, is "
        "insufficient."
    ),
    "return_loop": (
        "{t} itself influences an internal state which in turn influences {t}. The "
        "sign is unspecified."
    ),
    "positive_loop": (
        "An increase in {t} feeds back via an internal state to amplify {t} (net "
        "positive loop)."
    ),
    "negative_loop": (
        "An increase in {t} feeds back via an internal state to weaken {t} (net "
        "negative loop). A loss of {t} alone does not specify how {t} affects the "
        "internal state."
    ),
    "inhibitory_return": (
        "An internal quantity changes in response to {t} and inhibits or removes {t}. "
        "No sign of the first leg is assumed."
    ),
    "excitatory_return": (
        "An internal quantity changes in response to {t} and promotes {t}. No sign of "
        "the first leg is assumed."
    ),
}
RELAY = (
    "A path from {s} to {t} runs through an evolving internal variable BEFORE first "
    "reaching {t}. A feedback path in which {s} first affects {t} and only then "
    "affects the internal variable does not meet this condition."
)
REMOTE = {
    "upstream": RELAY,
    "exclusive_relay": (
        "Influence from {s} reaches {t} ONLY via an evolving internal stage. A route "
        "to {t} bypassing all such stages is excluded. Naming one mediated path does "
        "not itself rule out others."
    ),
    "positive_relay": RELAY + " The mediated contribution has a positive sign.",
    "negative_relay": RELAY + " The mediated contribution has a negative sign.",
    "adaptation": (
        "{t} recovers toward its previous value WHILE a change of {s} is maintained. "
        "A return only after switching the change off does not qualify."
    ),
    "opposition": (
        "An internal action counteracts the effect of {s} on {t}. The internal action "
        "need not itself be driven by {s}."
    ),
    "limited_production": (
        "Production due to {s} on the way to {t} declines as a hidden resource is "
        "depleted."
    ),
    "increases_rate": (
        "{s} directly increases the rate of {t} at fixed remaining states. Mediation "
        "alone would not suffice."
    ),
    "decreases_rate": (
        "{s} directly decreases the rate of {t} at fixed remaining states. Mediation "
        "alone would not suffice."
    ),
    "positive_path": (
        "{s} promotes {t} through a positive contribution, directly or indirectly."
    ),
    "negative_path": (
        "{s} inhibits {t} through a negative contribution, directly or indirectly."
    ),
}
LANGUAGE = LOCAL | REMOTE
PROJECTIONS = {
    "positive_relay": ("upstream", "positive_path"),
    "negative_relay": ("upstream", "negative_path"),
    "exclusive_relay": ("upstream",),
    "increases_rate": ("positive_path",),
    "decreases_rate": ("negative_path",),
    "positive_loop": ("return_loop", "inhibitory_return", "excitatory_return"),
    "negative_loop": ("return_loop", "inhibitory_return", "excitatory_return"),
    "return_loop": ("inhibitory_return", "excitatory_return"),
}
INSTRUCTIONS = """
Read one statement and test one specific property. Use only what the statement
says, including its necessary implications. Read descriptions of what the
mechanism does as requirements. Ignore what is customary or physically
plausible. Never infer a sign or route from a name alone. Match the exact roles
even when several quantities occur together.

Imagine two designs, both free to satisfy all the other requirements.
'without' asks: could a design OMIT the property and still obey the text?
'with' asks: could a design INCLUDE the property and still obey the text?
yes means compatible, no means a contradiction. If the statement is silent,
both designs are compatible. 'may' or 'not required' does not mean forbidden.
If the text is ambiguous, use unclear. Only mark explicit_permission yes
when freedom to use the specific property is actually expressed.
Copy an exact continuous quote supporting your decision into evidence. Include
the relevant action and any qualification. Use an empty string for silence.
Give a short reason before deciding the two cases.
"""


@dataclass(frozen=True, order=True)
class Probe:
    source: str
    target: str
    kind: str


def normalize(kind: str) -> str:
    return "upstream" if kind == "hidden_relay" else kind


def packet(aliases: dict, statement: str, probe: Probe) -> dict:
    """Delimit untrusted public data. Do not supply the example's origin or label."""
    s, t, k = probe.source, probe.target, probe.kind
    if (
        not isinstance(statement, str)
        or not 0 < len(statement.strip()) <= 6000
        or not all(
            re.fullmatch("[uy][1-9][0-9]*", a)
            and isinstance(v, str)
            and 0 < len(v.strip()) <= 160
            for a, v in aliases.items()
        )
        or k not in LANGUAGE
        or s not in aliases
        or t not in aliases
        or not t.startswith("y")
        or (k in LOCAL) != (s == t)
    ):
        raise ValueError("Invalid public scope or property")

    def name(a):
        return f"{a} ({aliases[a]})"

    payload = {
        "aliases": aliases,
        "statement": statement,
        "property": LANGUAGE[k].format(s=name(s), t=name(t)),
    }
    world = _enum("yes", "no", "unclear")
    return {
        "messages": [
            {"role": "system", "content": INTRO + INSTRUCTIONS},
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
            },
        ],
        "schema": _obj(
            evidence=TEXT,
            reason=TEXT,
            without=world,
            **{"with": world},
            explicit_permission=_enum("yes", "no"),
        ),
    }


def vote(statement: str, ballot: dict) -> str:
    """Decode the two admissibility decisions and check grounding."""
    if ballot["status"] != "parsed":
        return "invalid"
    ans = ballot["answer"]
    key = ans["without"], ans["with"]
    stated = ans["explicit_permission"] == "yes"
    if key == ("yes", "yes"):
        label = "permitted" if stated else "unstated"
    elif stated:
        return "unclear"
    else:
        label = {("yes", "no"): "forbidden", ("no", "yes"): "required"}.get(
            key, "unclear"
        )
    quote = ans["evidence"].strip()
    if label != "unstated" and (not quote or quote not in statement):
        return "ungrounded"
    return label


def consensus(statement: str, ballots: list[dict]) -> dict:
    """Votes on two possible designs. Allow nonbinding subtypes to pool."""
    if sorted(b["seed"] for b in ballots) != sorted(SEEDS):
        raise ValueError("Need exactly the registered seeds")
    labels = [vote(statement, b) for b in sorted(ballots, key=lambda b: b["seed"])]
    c = Counter(labels)
    result = "unclear"
    if c["required"] and c["forbidden"]:
        result = "inconsistent"
    elif c["required"] >= 2 or c["forbidden"] >= 2:
        result = "required" if c["required"] >= 2 else "forbidden"
    elif c["permitted"] + c["unstated"] >= 2:
        result = (
            "permitted"
            if c["permitted"] >= 2
            else ("unstated" if c["unstated"] >= 2 else "optional")
        )
    return {"status": result, "votes": labels}
