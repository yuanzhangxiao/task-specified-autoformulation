"""Early information feasibility, before spending either initial fitting budget.

The reference enumeration is run without fits. Its full recorded priority
allows applying the same feasibility test before either truncation, keeping
ineligible positions empty in the screen-only comparison.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace

from scripts.discovery_llm import protocol as p
from scripts.discovery_llm import questions
from scripts.feedback_paths import graph
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import bounds, requirements, search
from scripts.model_discovery import construct

from . import ports, regenerate
from .intervals import Intervals

ARMS = ("unchanged", "screen", "regenerate")


def historical(s, before, base):
    """Read only the exact previous initial turn. Validate the public prompt."""
    lang = base["language"]
    if lang["policy"] != "static" or len(lang["turns"]) != 1:
        raise ValueError("Not a shared first turn")
    (turn,) = lang["turns"]
    problem = before.problem
    brief = problem.data.brief
    root = s.base / "frozen/language/0"
    request = questions.invitation(brief, lang["profile"], turn=0)
    if p.load(root / "plan.json", turn["plan"]) != request:
        raise ValueError("Mismatched sketch request")
    batch = p.load(root / "responses.json", turn["replies"])
    offered = questions.decode(brief, request, batch)
    if len(offered) != base["sketch_requests"] or len(offered) != 4 or problem.records:
        raise ValueError("Unexpected initial slate")
    return replace(problem, records=offered)


def test_offer(problem, ev, m):
    """Sound clean exclusions. Inability to identify a path is not an exclusion."""
    m.validate(problem.data.brief)
    blocked = ports.forbidden(problem, m.edges)
    if ev.errors:
        raise ValueError("No noisy-construction evidence contract")
    if ev.impossible:
        return "information_conflict"
    if blocked:
        return "forbidden"
    if ev.missing(m.edges):
        return "contradiction"
    return "eligible"


def _joint(problem, ev, nom, seeds, obs):
    brief = problem.data.brief
    rows = problem.data.rows
    proof = nom["joint"]
    prior = proof.get("ideas", {})
    judged = {}
    models = {}
    count = 0
    for item in search.generate(
        nom["descriptors"],
        requirements.read(brief, nom["hints"]),
        search.directions(brief, rows),
        seeds,
        obs,
    ):
        count += 1
        m = item.model
        key = m.key
        if key in judged:
            continue
        if prior:
            r = prior[key]
            if (item.label, item.family, item.source) != (
                r["name"],
                r["family"],
                r["source"],
            ):
                raise ValueError("Changed joint enumeration")
        try:
            m.validate(brief)
        except ValueError:
            judged[key] = "invalid"
            continue
        judged[key] = test_offer(problem, ev, m)
        models[key] = m
    if prior and (prior.keys() != judged.keys() or count != proof["counts"]["emitted"]):
        raise ValueError("Joint proof and replay disagree")
    return judged, models


def _groups(problem, items):
    """Pair native start 0 with 1, independent of dictionary serialization order."""
    names = list(items)
    if len(names) % 2 or len(names) > 20:
        raise ValueError("Missing paired start")
    for a, b in zip(names[::2], names[1::2], strict=True):
        v, w = items[a], items[b]
        if v["start"] != 0 or w != v | {"start": 1}:
            raise ValueError("Mismatched structural pair")
        yield (a, b), graph.restore(problem.data.brief, v["model"])


def _streams(problem, ev, nom):
    b = problem.data.brief
    # Use construction order in memory, not lexical ordering of slot handles.
    opts, seeds, summary = construct.coupled(problem, nom["descriptors"])
    if summary != nom["positional"]:
        raise ValueError("Changed sketch screening")
    pos = locks.plain({k: asdict(v) for k, v in opts.items()})
    priorities = nom["joint"].get("priority", [])
    joint = {k: v for k, v in nom["slots"].items() if k not in pos}
    if nom["slots"] != pos | joint:
        raise ValueError("Missing positional graph")
    obs = bounds.observe(b, problem.data.rows, clean=True)
    answers, models = _joint(problem, ev, nom, seeds, obs)
    all_pos, _, _ = construct.coupled(replace(problem, records=()), nom["descriptors"])
    options = [v for v in all_pos.values() if v.start == 0]
    early = {v.model.key: test_offer(problem, ev, v.model) for v in options}
    early.update({m.key: test_offer(problem, ev, m) for m in seeds.values()})
    yield "positional", pos, early, [(v.model, v.label) for v in options], None
    enrolled = [m.key for _, m in _groups(problem, joint)]
    if enrolled != priorities[: len(enrolled)] or len(enrolled) != min(
        search.STRUCTURES, len(priorities)
    ):
        raise ValueError("The inherited joint shortlist cannot be reproduced")
    rest = [
        (models[k], nom["joint"]["ideas"][k]["name"])
        for k in priorities[len(enrolled) :]
    ]
    yield "joint", joint, answers, rest, obs


def build(problem):
    """Make all three menus from data and public sketches, with no optimizer."""
    ev = Intervals(problem.data)
    nom = construct.nominate_all(problem)
    rosters = {"unchanged": nom["slots"], "screen": {}, "regenerate": {}}
    records = {}
    occupied = {
        graph.restore(problem.data.brief, v["model"]).key for v in nom["slots"].values()
    }
    for name, old, verdicts, options, obs in _streams(problem, ev, nom):
        missing = []
        slots = {}
        actions = {}
        for pair, m in _groups(problem, old):
            decision = verdicts[m.key]
            actions[pair[0]] = {"pair": list(pair), "key": m.key, "state": decision}
            if decision == "eligible":
                slots.update({k: old[k] for k in pair})
            else:
                missing.append((pair, m))
        rosters["screen"].update(slots)
        restored = []
        for m, label in options:
            if len(restored) == len(missing):
                break
            if m.key in occupied or verdicts[m.key] != "eligible":
                continue
            restored.append((m, "alternate", label))
            occupied.add(m.key)
        fresh, log = regenerate.generate(
            problem,
            ev,
            [m for _, m in missing],
            occupied,
            len(missing) - len(restored),
            obs,
        )
        for item in fresh:
            if item.model.key in occupied:
                raise ValueError("Duplicated replacement")
            restored.append((item.model, "bridge", item.changes[-1]["mode"]))
            occupied.add(item.model.key)
        for (pair, _), (m, kind, label) in zip(missing, restored, strict=False):
            actions[pair[0]]["replacement"] = {
                "strategy": kind,
                "label": label,
                "key": m.key,
            }
            for i, key in enumerate(pair):
                slots[key] = regenerate.offer(m, label, i)
        rosters["regenerate"].update(slots)
        records[name] = {
            "slots": actions,
            "before_shortlist": verdicts,
            "counts": dict(Counter(verdicts.values())),
            "regeneration": log,
        }
    for arm, slots in rosters.items():
        if len(slots) > 40 or not set(slots) <= nom["slots"].keys():
            raise ValueError("Exceeded the original two streams")
        if arm != "unchanged":
            for x in slots.values():
                m = graph.restore(problem.data.brief, x["model"])
                if test_offer(problem, ev, m) != "eligible":
                    raise ValueError("A screened slot is still invalid")
    return locks.plain(
        {
            "original": nom,
            "streams": records,
            "arms": rosters,
            "evidence": ev.describe(),
        }
    )


def match(menu, folder, pool):
    """The current constructor must reproduce all historical nomination data."""
    original = ids.read(folder / "nominations.json", pool["nominations"])
    if original != {
        ids.DIGEST: pool["nominations"],
        "plan": pool["plan"],
        **menu["original"],
    }:
        raise ValueError("Changed nomination archive")
