"""Two public-only checklists with finite answers and line-level provenance."""

from __future__ import annotations

import json
from collections import defaultdict

from jsonschema import Draft202012Validator, ValidationError

from scripts.feedback_paths.campaign import _unique
from scripts.feedback_paths.public import Brief
from scripts.feedback_paths.questions import INTRO, _array, _enum, _obj

SEEDS = (1723, 2203, 2729)
KINDS = ("routes", "dynamics")

GUIDE = """
Read only the scientific mechanism requirements explicitly stated in the document.
This is a checklist, not equation design or interpretation from prior knowledge.
Do not infer ANY requirement from a name, customary law, available input, list
of units, hypothetical 'if', or a general plausibility or formatting instruction.
For each nonempty decision cite the exact ONE line ID of the requirement.
'none' means no such requirement was stated or its direction is unclear.
Use citation 'none' for an empty decision. A second independent checklist
addresses the other questions. Under uncovered list line IDs of explicit causal
requirements outside BOTH checklists, if any. Identities of the hidden variables,
units, parameter values and initial conditions are outside this exercise.
Checklist 1 concerns paths between distinct public quantities, signs on those
paths, direct effects, sustained compensation and depletion-limited production.
Checklist 2 concerns internal feedback to the same output and joint consumption.
"""

ROUTES = """
Answer checklist 1. Work through each ordered pair S_to_T separately.
relay concerns S affecting T through an evolving internal stage before
reaching T. A state driven by T itself in a feedback loop does not suffice.
Choose 'via' when this path is requested and a simultaneous direct channel
is not excluded. Choose 'only_via' when the transmitted effect must wait
for that stage or must pass through it. Ask whether allowing the effect to
arrive immediately as well would violate the statement. If it would, use
'only_via'. A mere mention of an intermediate does not prohibit other routes.
relay_sign means the sign of this mediated contribution if implied by the
wording. Two successive increases imply positive. A driver scaling positive
production that subsequently reaches T has a positive mediated contribution.
direct means S itself promotes or inhibits T's rate with other states fixed.
Treat explicit mutual inhibition or excitation between measured quantities
as two such directions. Never fill direct just because you filled relay.
compensation asks whether T must return toward its prior value during
a sustained change in S. A return due to removal of the drive does not count.
limited_production means the positive flow from S toward T must diminish
as a finite hidden resource is used up. Do not confuse this with simultaneous
removal of T and a resource, which belongs to checklist 2.
For compensation and limited_production return the line ID itself or 'none'.
"""

DYNAMICS = """
Answer checklist 2 for each output separately. feedback asks whether this
very output must drive an internal state that returns to influence the
same output. Choose 'negative' for a self-weakening response, 'positive'
for self-amplification and 'unsigned' for a required return of unknown sign.
The sign is the product round the loop. Consider each member when the
same effect is required for each of a group. An external input through a
dynamic stage alone is not self-feedback. A direct cross-effect between
two measured outputs alone is not hidden self-feedback either.
shared_loss asks whether removal of this measured quantity must also consume
a hidden stock involved in the removal by the same process. Return the
line ID itself or 'none'. Do not assume an unspecified physical balance.
"""


def lines(brief: Brief) -> dict[str, str]:
    """Use exact public lines as anchors, independently of section order."""
    return {
        f"L{i}": s.strip()
        for i, s in enumerate(brief.text.splitlines(), start=1)
        if s.strip()
    }


def pairs(brief: Brief, form: str) -> dict[str, tuple[str, str]]:
    if form == "routes":
        return {f"{s}_to_{t}": (s, t) for s in brief.keys for t in brief.y if s != t}
    if form == "dynamics":
        return {k: (k, k) for k in brief.y}
    raise ValueError("Unknown public form")


def packet(brief: Brief, form: str) -> dict:
    """No data, system identifiers, proposals, scores or privileged interpretations."""
    anchors = lines(brief)
    if not anchors:
        raise ValueError("Empty text")
    cite = _enum("none", *anchors)
    sign = _enum("none", "positive", "negative")
    if form == "routes":
        item = _obj(
            relay=_obj(
                mode=_enum("none", "via", "only_via"), relay_sign=sign, citation=cite
            ),
            direct=_obj(sign=sign, citation=cite),
            compensation=cite,
            limited_production=cite,
        )
        guide = ROUTES
    else:
        item = _obj(
            feedback=_obj(
                sign=_enum("none", "unsigned", "negative", "positive"), citation=cite
            ),
            shared_loss=cite,
        )
        guide = DYNAMICS
    fields = dict.fromkeys(pairs(brief, form), item)
    context = {
        "aliases": brief.keys,
        "public_lines": anchors,
        "answer_for": list(fields),
    }
    return {
        "messages": [
            {"role": "system", "content": INTRO + GUIDE + guide},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        "schema": _obj(
            decisions=_obj(**fields), uncovered=_array(_enum(*anchors), 0, 8)
        ),
    }


def decode(rec: dict, brief: Brief, form: str) -> dict:
    """Treat all generated bytes as data, including claims that follow the schema."""
    if rec["finish"] != "stop":
        return {"status": "unfinished"}
    text = rec["content"]
    if not isinstance(text, str) or len(text) > 20_000:
        return {"status": "bad_size"}
    try:
        answer = json.loads(text, object_pairs_hook=_unique)
        Draft202012Validator(packet(brief, form)["schema"]).validate(answer)
    except (ValueError, ValidationError, RecursionError):
        return {"status": "invalid"}
    return {"status": "parsed", "answer": answer}


def _items(item: dict, form: str):
    """Return entailed facts with the same citation. Never infer a stronger fact."""
    if form == "routes":
        route = item["relay"]
        if route["mode"] != "none":
            yield "hidden_relay", route["citation"]
            if route["mode"] == "only_via":
                yield "exclusive_relay", route["citation"]
            if route["relay_sign"] != "none":
                yield route["relay_sign"] + "_relay", route["citation"]
        direct = item["direct"]
        if direct["sign"] != "none":
            kind = (
                "increases_rate" if direct["sign"] == "positive" else "decreases_rate"
            )
            yield kind, direct["citation"]
        if item["compensation"] != "none":
            yield "adaptation", item["compensation"]
        if item["limited_production"] != "none":
            yield "limited_production", item["limited_production"]
    else:
        feedback = item["feedback"]
        if feedback["sign"] != "none":
            yield "return_loop", feedback["citation"]
            if feedback["sign"] != "unsigned":
                yield feedback["sign"] + "_loop", feedback["citation"]
        if item["shared_loss"] != "none":
            yield "shared_loss", item["shared_loss"]


def agreement(brief: Brief, records: list[dict]) -> dict:
    """Require two distinct seeds on the same citation, then remove implications."""
    anchors = lines(brief)
    votes = defaultdict(set)
    gaps = defaultdict(set)
    missing = []
    seen = set()
    for rec in records:
        form, seed = rec["form"], rec["seed"]
        if form not in KINDS or seed not in SEEDS or (form, seed) in seen:
            raise ValueError("Repeated or unregistered vote")
        seen.add((form, seed))
        if rec["status"] != "parsed":
            missing.append([form, seed])
            continue
        ans = rec["answer"]
        for line in ans["uncovered"]:
            gaps[line].add(seed)
        for label, (s, t) in pairs(brief, form).items():
            for kind, line in _items(ans["decisions"][label], form):
                if line in anchors and not (kind == "adaptation" and s not in brief.u):
                    votes[s, t, kind, line].add(seed)
                else:
                    missing.append([form, seed, s, t, kind])
    if len(seen) != len(KINDS) * len(SEEDS):
        raise ValueError("Incomplete public vote")
    supported = {k[:3]: k[3] for k, seeds in votes.items() if len(seeds) >= 2}
    undecided = sorted({k[:3] for k in votes} - supported.keys())
    claims = []
    for (s, t, kind), line in sorted(supported.items()):
        # No extra weight for both a statement and its logical consequence.
        if kind == "hidden_relay" and any(
            (s, t, k) in supported
            for k in ("positive_relay", "negative_relay", "exclusive_relay")
        ):
            continue
        if kind == "return_loop" and any(
            (s, t, k) in supported for k in ("positive_loop", "negative_loop")
        ):
            continue
        claims.append(
            {
                "source": s,
                "target": t,
                "kind": kind,
                "citation": line,
                "quote": anchors[line],
                "seeds": sorted(votes[s, t, kind, line]),
            }
        )
    return {
        "claims": claims,
        "missing": missing,
        "minority": [list(k) for k in undecided],
        "uncovered": {k: anchors[k] for k, v in gaps.items() if len(v) >= 2},
    }
