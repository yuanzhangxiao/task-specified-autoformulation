"""Spend a fixed nonlinear budget only after choices have been sealed."""

from __future__ import annotations

from time import process_time

from scripts.open_expansion import profile, search

from . import policies, validity


def profile_one(train: search.Training, family: str) -> dict:
    """Apply the same train-only checks to every provider and argument policy."""
    start = process_time()
    fit = profile.optimize(train.problem, family, train.pair, train.axis, "expansion")
    if fit["status"] == "fitted":
        witness = validity.witness(train.problem.design, fit)
        if witness:
            fit.update(status="singularity", witness=witness)
    return {"fit": fit, "seconds": process_time() - start}


def fit(info: dict, choices: dict) -> dict:
    """Cache results by expression within one case, charging each arm separately."""
    start = process_time()
    train = search.Training.make(info)
    if list(train.pair) != choices["pair"]:
        raise ValueError("Changed drivers")
    if any(validity.witness(train.problem.design, t) for t in search.wide(train.pair)):
        raise ValueError("Pole in starting library")
    base = search.joint(train, [])
    starting = {
        "winner": base["winner"],
        "subsets": base["subsets"],
        "seconds": process_time() - start,
    }
    cache = {}
    identical = {}

    def evaluate(menu):
        if len(menu) != search.WIDTH:
            raise ValueError("Wrong fitting budget")
        families = tuple(offer["family"] for offer in menu)
        if families in identical:
            return identical[families]
        rows = []
        seconds = 0.0
        for text in families:
            if not text:
                continue
            if text not in cache:
                cache[text] = profile_one(train, text)
            rows.append(cache[text]["fit"])
            seconds += cache[text]["seconds"]
        begin = process_time()
        result = search.joint(train, rows)
        joint = process_time() - begin
        entries = sum(t["evaluations"] for t in rows)
        if entries > search.WIDTH * profile.BUDGET:
            raise ArithmeticError("Exceeded budget")
        record = {
            "winner": result["winner"],
            "subsets": result["subsets"],
            "direct_recheck": result["direct_recheck"],
            "slots": len(menu),
            "joint_seconds": joint,
            "profile_seconds": seconds,
            "evaluations": entries,
            "fitted": sum(t["status"] == "fitted" for t in rows),
            "used": len(rows),
        }
        identical[families] = record
        return record

    draws = {}
    for j, arms in choices["draws"].items():
        if set(arms) != set(policies.POLICIES):
            raise ValueError("Incomplete fitting plan")
        draws[j] = {arm: evaluate(menu) for arm, menu in arms.items()}
    return {
        "starting": starting,
        "draws": draws,
        "cache": cache,
        "cpu_seconds": process_time() - start,
    }
