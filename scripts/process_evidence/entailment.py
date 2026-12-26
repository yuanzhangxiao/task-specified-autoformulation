"""Test necessity by asking what the same sentence would allow us to omit."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.feedback_paths import public
from scripts.feedback_paths.questions import INTRO, TEXT, _enum, _obj
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker

from . import campaign, clauses

PLAN = ids.PROJECT / "docs/PHASE_C_PROCESS_ENTAILMENT_PLAN.md"

# Local labels are never placed in a request.
FRESH = (
    (
        "shared_loss",
        False,
        "film",
        "motor setting",
        "Hidden belt speed determines how rapidly film is cut away. A separate "
        "brake slows the belt.",
    ),
    (
        "shared_loss",
        True,
        "ice",
        "lamp power",
        "Melting removes ice. Its rate depends on an unmeasured store of heat, "
        "which the same melting process depletes.",
    ),
    (
        "shared_loss",
        True,
        "ore",
        "shaft power",
        "An internal tool coating limits the rate of ore removal. For each unit of "
        "ore removed, part of the coating is spent.",
    ),
    (
        "shared_loss",
        False,
        "charge",
        "gate setting",
        "The charge drains faster with higher internal temperature. Draining warms "
        "the device.",
    ),
    (
        "accumulation",
        True,
        "position",
        "wheel speed",
        "An unobserved counter keeps a running total of rotations and influences "
        "position.",
    ),
    (
        "accumulation",
        False,
        "water volume",
        "pump speed",
        "Water volume builds up in the measured tank. A submerged float changes "
        "over time and throttles the pump.",
    ),
    (
        "accumulation",
        True,
        "force",
        "beam current",
        "Force is adjusted by an internal total obtained by summing the beam "
        "exposure from the start.",
    ),
    (
        "accumulation",
        False,
        "amplitude",
        "frequency",
        "An evolving hidden tuning parameter governs how amplitude responds to the "
        "frequency.",
    ),
    (
        "adaptation",
        False,
        "brightness",
        "supply",
        "A hidden regulator lets brightness recover after the supply returns to "
        "normal. At high supply the light stays brighter.",
    ),
    (
        "adaptation",
        True,
        "pitch",
        "tension",
        "Even as the new tension persists, an internal adjustment slowly restores "
        "the pitch it had before the change.",
    ),
    (
        "upstream",
        True,
        "angle",
        "handle movement",
        "Handle movement affects angle only through a spring whose extension is "
        "driven by the handle.",
    ),
    (
        "upstream",
        False,
        "depth",
        "inflow",
        "Inflow raises depth. A hidden release valve counters this increase by "
        "responding to the resulting depth alone.",
    ),
)

INSTRUCTIONS = """
Do a textual entailment test, not a plausibility test. Consider each y separately.
In each field imagine a design that OMITS one property. Could that design
still satisfy every word of the quoted statement? A hidden quantity is
an unmeasured internal variable. Only use the supplied words and aliases.

Give 'required' only if the omission contradicts the text. In that case
copy the shortest exact continuous clause showing the missing property
as evidence, including the relevant verb. Give 'allowed' for compatible
omissions (including when the property is simply not specified), with
evidence set to an empty string. Use 'unclear' for ambiguous wording.

shared_loss: Omit consumption of the hidden quantity BY THE VERY SAME
process that removes y at a rate depending on that hidden quantity.
Could a design instead let the hidden quantity change for independent
reasons or even increase? If that is allowed, shared_loss is not required.
accumulation: Omit the requirement that the hidden quantity accumulate,
sum or integrate something. Could it simply evolve over time? Build-up
of y itself is irrelevant.
For each supplied u:
adaptation: Omit return of y towards its old value WHILE a sustained
change of u is still present. Consider reaching a new value or recovering
only after the change ends.
opposition: Omit the requirement for an internal action counteracting
the effect of u on y.
upstream: Omit a path from u through a hidden quantity to y that avoids
first going through y. For example, could u first change y and y then
drive a feedback loop? If the answer is yes this route is optional.
A hidden quantity opposing the effect does not by itself identify its input.
"""


def question(names: dict, statement: str):
    answer = _obj(verdict=_enum("allowed", "required", "unclear"), evidence=TEXT)
    relation = _obj(adaptation=answer, opposition=answer, upstream=answer)
    item = _obj(
        shared_loss=answer,
        accumulation=answer,
        supplied=_obj(**{k: relation for k in names if k.startswith("u")}),
    )
    return {
        "messages": [
            {"role": "system", "content": INTRO + INSTRUCTIONS},
            {
                "role": "user",
                "content": json.dumps(
                    {"aliases": names, "statement": statement}, ensure_ascii=False
                ),
            },
        ],
        "schema": _obj(**{k: item for k in names if k.startswith("y")}),
    }


def documents(briefs):
    for code, line, names, text in campaign.documents(briefs):
        yield "critique", code, line, names, text
    for i, (_, _, y, u, text) in enumerate(FRESH):
        for mode in ("original", "critique"):
            yield mode, "fresh", str(i), {"u1": u, "y1": y}, text


def stage(root, briefs):
    base, _, _ = campaign.stage(root, briefs)
    mapping = {}
    rows = {}
    for mode, code, line, names, text in documents(briefs):
        if code == "fresh" and code in briefs:
            raise ValueError("Reserved control name")
        body = (
            question(names, text) if mode == "critique" else clauses.packet(names, text)
        )
        for seed in clauses.SEEDS:
            x = delivery.request(body, seed, "direct", "process", cap=1024)
            k = worker.digest(x)
            rows[k] = x
            mapping.setdefault(k, []).append([mode, code, line, seed])
    jobs = {"challenge": delivery.plan(list(rows.values()), PLAN)}
    pin = delivery.manifest(
        root,
        "challenge",
        jobs,
        {"requests": mapping, "baseline": base, "source": ids.sha(Path(__file__))},
    )
    return pin, mapping, jobs


def majority(text, ballots):
    """A supported assertion requires exact evidence in at least two replies."""
    if sorted(b["seed"] for b in ballots) != sorted(clauses.SEEDS):
        raise ValueError("Expected three distinct votes")
    grouped = {}
    for rec in ballots:
        if rec["status"] != "parsed":
            continue
        for t, entries in rec["answer"].items():

            def submit(s, kind, answer, *, target=t, seed=rec["seed"]):
                label = answer["verdict"]
                cite = answer["evidence"].strip()
                if label == "required" and (not cite or cite not in text):
                    label = "ungrounded"
                grouped.setdefault((s, target, kind), []).append([seed, label, cite])

            for kind in ("shared_loss", "accumulation"):
                submit(t, kind, entries[kind])
            for s, items in entries["supplied"].items():
                for kind, v in items.items():
                    submit(s, kind, v)
    result = []
    for (s, t, kind), votes in sorted(grouped.items()):
        cnt = Counter(v[1] for v in votes)
        label = next((k for k in ("required", "allowed") if cnt[k] >= 2), "unclear")
        result.append(
            {
                "source": s,
                "target": t,
                "kind": kind,
                "verdict": label,
                "votes": sorted(votes),
            }
        )
    return result


def baseline(vote, kind):
    if any(item["kind"] == kind for item in vote["claims"]):
        return "required"
    # At least two successful responses are needed for a definite negative.
    bad = set(vote["missing"]) | {r[0] for r in vote["ungrounded"]}
    return "allowed" if len(bad) < 2 else "unclear"


def collect(root: Path, briefs: dict, pin: str, first: str):
    expected, mapping, jobs = stage(root, briefs)
    if (
        expected != pin
        or campaign.collect(
            root, briefs, ids.read(root / "challenge_plan.json", pin)["baseline"]
        )
        != first
    ):
        raise ValueError("Changed reading protocol")
    initial = ids.read(root / "processes.json", first)
    replies = delivery.responses(root, jobs)
    texts = {(m, c, line): (n, t) for m, c, line, n, t in documents(briefs)}
    ballots = {key: [] for key in texts}
    for ticket, links in mapping.items():
        for m, c, line, seed in links:
            names, text = texts[m, c, line]
            query = (
                question(names, text)
                if m == "critique"
                else clauses.packet(names, text)
            )
            parsed = clauses.decode(replies[ticket], query)
            ballots[m, c, line].append({"seed": seed, "request": ticket, **parsed})
    readings = {}
    old = {}
    for (mode, c, line), values in ballots.items():
        text = texts[mode, c, line][1]
        if mode == "critique":
            readings.setdefault(c, {})[line] = {
                "quote": text,
                "tests": majority(text, values),
                "votes": values,
            }
        else:
            old[line] = clauses.agree(text, values)
    controls = []
    for panel in ("controls", "fresh"):
        tests = readings.pop(panel)
        for i, item in sorted(tests.items(), key=lambda r: int(r[0])):
            kind, truth, *_ = (campaign.CONTROLS if panel == "controls" else FRESH)[
                int(i)
            ]
            prior = initial["controls"][int(i)] if panel == "controls" else old[i]
            v = next(
                (v["verdict"] for v in item["tests"] if v["kind"] == kind), "unclear"
            )
            controls.append(
                {
                    "panel": panel,
                    "index": int(i),
                    "kind": kind,
                    "expected": truth,
                    "original": baseline(prior, kind),
                    "critique": v,
                    "record": item,
                }
            )
    return ids.write(
        root / "entailment.json",
        {
            "plan": pin,
            "prior": first,
            "receipts": {k: delivery.cost(v) for k, v in replies.items()},
            "controls": controls,
            "tasks": readings,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--collect", nargs=2)
    a = p.parse_args()
    roster = public.roster(a.pilot)[1]
    print(
        collect(a.root, roster, *a.collect) if a.collect else stage(a.root, roster)[0]
    )
