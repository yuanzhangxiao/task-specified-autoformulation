"""One immutable parent and one revision policy, identical across all variants."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.phase_c_run import evidence

from . import placement, rank, review, suggest, trial

FIRST = [0, 1]
WIDE = [2, 3, 4]
FINAL = [5, 6, 7]


def initial(study, text):
    grid = study.grid()
    model = study.team.initial()
    check = study.review(model, grid)
    if check["problems"]:
        raise ValueError(f"Parent replay failed: {check['problems']}")
    proof = evidence.constraints(text, study.rows)
    audit = evidence.audit(proof, study.record)
    return {
        "grid": grid,
        "base": {"id": "origin", "model": model, "review": check},
        "mechanisms": audit,
        "scope": proof["contract"]["scope"],
        "calibration": proof["probability"],
    }


def screen(study, grid, inc, *, expand, old=None, proposals=None):
    """Run the location rule before looking at any suggested operations."""
    flags = inc["review"]["report"]["repeated"]
    model = inc["model"]
    old = old or []
    try:
        prof = placement.profile(
            study.team, model, grid["fit"], study.rows, study.sd, flags
        )
    except (ArithmeticError, np.linalg.LinAlgError):
        # This is a numerical warning. Leave coefficient-only attempts available.
        return {
            "refit": np.flatnonzero(study.team.ranges(model) > 0.0).tolist(),
            "activation": {"ask": False, "reason": "unresolved_local_sensitivity"},
            "bank": [],
        }
    out = {"refit": prof.refit, "costs": prof.costs, "bank": []}
    if not expand:
        return out
    try:
        site, receipt = placement.select(study.team, model, grid["fit"], prof, flags)
        out["activation"] = receipt
        if site is None:
            return out
        pool, diagnostics = rank.pool(site, old, proposals)
    except (ArithmeticError, np.linalg.LinAlgError):
        return out | {"activation": {"ask": False, "reason": "unresolved_projection"}}
    bank = rank.allocate(pool, include_lm=False)
    out.update(bank=bank, operations=diagnostics, ranking=[c.record() for c in pool])
    mode = study.team.law.ports[site.port].mode
    if receipt["ask"]:
        out["packet"] = suggest.packet(site, mode, old, flags)
    if proposals is not None:
        winners = rank.allocate(pool, include_lm=True)
        out["combined"] = rank.match(winners, bank)
    return out


def cards(data, field):
    row = data.get(field, data["bank"])
    if len(row) > 3:
        raise ValueError("Too many proposals")
    return [*row, *([None] * (3 - len(row)))]


def assignment(root: Path, pin, ref):
    return root / "runs" / ref["public"], content_hash([pin, ref])


def prepare(study: review.Study, text: str, folder: Path, key: str):
    """Two common fit slots, then a single shared broad pass and a fresh screen."""

    def take(tag, make):
        return trial.save(folder, tag, key, make)

    parent = take("origin", lambda: initial(study, text))
    grid = parent["grid"]
    base = parent["base"]
    before = take("initial_profile", lambda: screen(study, grid, base, expand=False))
    shared = take(
        "common",
        lambda: trial.decide(
            study, folder, grid, base, base, key, before["refit"], FIRST, [None] * 2
        ),
    )
    after = shared["winner"]
    first = take("round_one", lambda: screen(study, grid, after, expand=True))
    broad = take(
        "broad",
        lambda: trial.decide(
            study,
            folder,
            grid,
            base,
            after,
            key,
            first["refit"],
            WIDE,
            cards(first, "bank"),
        ),
    )
    prior = [item["term"] for item in first["bank"]]
    evidence = take(
        "round_two",
        lambda: screen(study, grid, broad["winner"], expand=True, old=prior),
    )
    return {
        "packet": evidence.get("packet"),
        "activation": evidence["activation"],
        "ready": content_hash([parent, before, shared, first, broad, evidence]),
    }


def finish(study, folder, key, ready, *, hybrid=False, response=None):
    def load(tag):
        return trial.source(folder, tag, key)

    parent = load("origin")
    base = parent["base"]
    grid = parent["grid"]
    first, second = load("round_one"), load("round_two")
    shared, broad = load("common"), load("broad")
    if ready != content_hash(
        [parent, load("initial_profile"), shared, first, broad, second]
    ):
        raise ValueError("Unmatched common training decisions")
    after = shared["winner"]

    def take(name, make):
        return trial.save(folder, name, key, make)

    if not hybrid:
        a1 = take(
            "refit_one",
            lambda: trial.decide(
                study, folder, grid, base, after, key, first["refit"], WIDE, [None] * 3
            ),
        )
        profile = take(
            "refit_profile", lambda: screen(study, grid, a1["winner"], expand=False)
        )
        a2 = take(
            "refit_two",
            lambda: trial.decide(
                study,
                folder,
                grid,
                base,
                a1["winner"],
                key,
                profile["refit"],
                FINAL,
                [None] * 3,
            ),
        )
        b2 = take(
            "bank",
            lambda: trial.decide(
                study,
                folder,
                grid,
                base,
                broad["winner"],
                key,
                second["refit"],
                FINAL,
                cards(second, "bank"),
            ),
        )
        return {"A": content_hash([a1, profile, a2]), "B": content_hash(b2)}
    credential = content_hash([ready, response])
    if response is None:
        review = second
    else:
        earlier = [q["term"] for q in first["bank"]]
        review = trial.save(
            folder,
            "competition",
            credential,
            lambda: screen(
                study,
                grid,
                broad["winner"],
                expand=True,
                old=earlier,
                proposals=response,
            ),
        )
        for field in ("bank", "packet", "refit", "activation"):
            if content_hash(review.get(field)) != content_hash(second.get(field)):
                raise ValueError("20B altered the common evidence")
    c2 = trial.save(
        folder,
        "combined",
        credential,
        lambda: trial.decide(
            study,
            folder,
            grid,
            base,
            broad["winner"],
            key,
            review["refit"],
            FINAL,
            cards(review, "combined"),
        ),
    )
    return {
        "C": content_hash(c2),
        "response_key": credential,
        "competition": content_hash(review),
    }


def models(folder, key, ready, controls, combo):
    """Load final sealed arms and their cost records with upstream cross-checks."""

    def read(name):
        return trial.source(folder, name, key)

    parent = read("origin")
    shared, broad, first, second = map(
        read, ("common", "broad", "round_one", "round_two")
    )
    if ready != content_hash(
        [parent, read("initial_profile"), shared, first, broad, second]
    ):
        raise ValueError("Changed shared branch")
    a1, a2, b = map(read, ("refit_one", "refit_two", "bank"))
    if controls != {
        "A": content_hash([a1, read("refit_profile"), a2]),
        "B": content_hash(b),
    }:
        raise ValueError("Changed numerical control")
    credential = combo["response_key"]
    c = trial.source(folder, "combined", credential)
    contest = (
        trial.source(folder, "competition", credential)
        if (folder / "competition.json").exists()
        else second
    )
    if content_hash(c) != combo["C"] or content_hash(contest) != combo["competition"]:
        raise ValueError("Changed final competition")
    arms = {}
    for label, middle, last in (("A", a1, a2), ("B", broad, b), ("C", broad, c)):
        slots = shared["slots"] + middle["slots"] + last["slots"]
        if [r["slot"] for r in slots] != list(range(8)):
            raise ValueError("Incomplete allocation")
        arms[label] = last["winner"] | {
            "slots": slots,
            "intermediate": middle["winner"]["id"],
        }
    return parent, arms, contest
