"""Replay scientific decisions without modifying the enrolled candidates."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from scripts.effect_verifier import library
from scripts.graph_release import locks
from scripts.hypothesis_selection import policy
from scripts.independent_verifier import selection, sources, witness
from scripts.joint_construction import replay as mask

from . import actors, corpus, response, verify


def restore(j: corpus.Job, base: Path, t, key: str) -> verify.Fit:
    row = j.old["models"][key]
    trial = j.fits.get(key)
    actions = tuple(row["cases"]["effects"]["checks"][1:])
    saved = None
    if j.curves:
        item = j.curves[key]
        path = sources.verified(base / "curves" / item["path"], item["sha256"])
        saved = np.load(path, allow_pickle=False)
    if trial is None or "model" not in trial["option"]:
        if saved is None or row["signed"] is not None:
            raise ValueError("Missing typed fitted equation")
        p = witness.profile(row)
        r = actors.Realization(
            p, t.brief.y, None, (), frozenset(), None, row["observation"]
        )
        return verify.Fit(r, saved, None, None, actions)
    if trial["result"]["loss"] != row["loss"]:
        raise ValueError("Mismatched fit")
    m = verify.Fit.restore(t, trial, actions)
    if locks.plain(library.identity(m.r.profile)) != row["graph"]:
        raise ValueError("Changed fitted topology")
    if saved is not None and not np.allclose(
        m.predictions, saved, rtol=1e-8, atol=1e-11
    ):
        raise ValueError("Different rollout")
    return m


def armed(t, program, law, calibration, masked):
    """Rebind to a namespace without prose or original units after interpretation."""
    if masked:
        b, rows = mask.rename(t.brief, t.rows)
        sd = {b.keys[y]: law["target_sd"][t.brief.keys[y]] for y in b.y}
        t = replace(t, brief=b, rows=rows)
        law = law | {"target_sd": sd}
    context = verify.Context.build(
        t, program, law, calibration["level_q"], calibration["pair_q"]
    )
    return t, context


def sizes(t, ctx, predicted=None) -> list[dict]:
    out = []
    for q, assessment in ctx.steps.items():
        k = t.brief.y.index(q.target)
        name = t.brief.keys[q.target]
        if not assessment.schedule:
            continue
        if predicted is not None:
            y = predicted[:, k]
            h = 0.0
        else:
            y = np.asarray([row["targets"][name] for row in t.rows])
            h = ctx.pair_cutoff * ctx.observations.sd[q.target]
        for p, r in zip(assessment.schedule.pairs, assessment.steps, strict=True):
            out.append(
                {
                    "source": q.source,
                    "target": q.target,
                    "on": p.on,
                    "off": p.off,
                    "base": p.prefix[-1],
                    "end": p.held[-1] if p.held else None,
                    "established": r["established"],
                }
                | response.matched_features(p, y, t.rows[p.on]["time"], h)
            )
    return out


def choices(pool: list[policy.Candidate], covered: bool) -> dict:
    result = selection.recommend(pool, covered)
    other = selection.recommend(pool[::-1], covered)
    if result != other:
        raise ValueError("Order changed the choice")
    return result


def candidate(m: verify.Fit, old: policy.Candidate, checks: list) -> policy.Candidate:
    return replace(
        old, findings=tuple(checks), pattern=policy.signature(m.r.profile, checks)
    )


def arm_summary(pool, covered):
    projected = choices(pool, True)
    return {
        "declared": projected,
        "complete": projected if covered else choices(pool, False),
    }


def evaluate(
    j: corpus.Job, base: Path, calibration: dict, masked: bool = False
) -> dict:
    t, program, law = j.public(base)
    t, ctx = armed(t, program, law, calibration, masked)
    prev = j.old["selection"]["effects"]
    slots = prev["declared"]["qualified"]
    if not program.binding or slots != prev["complete"]["qualified"]:
        raise ValueError("No comparable choices")
    models = {}
    new_pool, conjunction = [], []
    old_complete = not j.old["scope"]["coverage"]["unbound"]
    for name, row in sorted(j.old["models"].items(), reverse=masked):
        old = selection.candidate(name, row, "effects")
        m = restore(j, base, t, name)
        assessment = verify.check(t.brief, m, ctx, t.data.mesh)
        hard = assessment["checks"]
        if hard[0] != old.findings[0]:
            raise ValueError("Different formal requirement")
        revised = candidate(m, old, hard)
        both = candidate(m, old, hard + list(old.findings[1:]))
        if name in slots:
            new_pool.append(revised)
            conjunction.append(both)
        models[name] = assessment | {
            "eligible": name in slots,
            "loss": old.loss,
            "cost": list(old.cost),
            "previous": old.grade("protected"),
            "grade": revised.grade("protected"),
            "both": both.grade("protected"),
            "penalties": list(revised.penalties("protected")),
            "features": ctx.observations.diagnostics(m.predictions),
            "returns": sizes(t, ctx, m.predictions),
        }
    ranks = arm_summary(new_pool, program.covered)
    combo = arm_summary(conjunction, program.covered)
    for version in (ranks, combo):
        for k in ("declared", "complete"):
            for item in ("reference", "band", "qualified"):
                x, y = version[k][item], prev[k][item]
                if (
                    (x["key"], x["loss"]) != (y["key"], y["loss"])
                    if item == "reference"
                    else x != y
                ):
                    raise ValueError("Changed numerical pool")
    return locks.plain(
        {
            "token": j.token,
            "panel": j.panel,
            "code": j.code,
            "program": asdict(program),
            "complete": program.covered,
            "old_complete": old_complete,
            "previous": prev,
            "selection": ranks,
            "both": combo,
            "observations": sizes(t, ctx),
            "models": models,
        }
    )
