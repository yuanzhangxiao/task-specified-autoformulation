"""Rescore the *same* new pairs under different mathematical libraries.

The first comparison and transfer of earlier proposals were registered.
Full-library and nonlinear-loss sensitivities are exploratory. No fitting,
measurements, training events or validation outcomes enter these counts.
"""

from __future__ import annotations

from . import catalog, certificate, competition, matched, recombine


def libraries(db: dict, loss: dict | None) -> dict:
    """Fix each library before classifying any of the new statements."""
    menus = {"original": matched.PRED, "menu": recombine.feasible_predictions()}
    if db["answers"]:
        menus["qwen"] = {
            k: certificate.prediction(certificate.compile_family(db["library"][k]))
            for k in catalog.choices(db, catalog.BOTH)
        }
    if loss:
        for arm in ("plain", "guided", "control"):
            if arm not in loss["profile"]:
                continue
            extra = {}
            for s in loss["offers"]:
                if key := s["checks"][arm].get("id"):
                    v = db["slots"][s["slot"]]["claim"]
                    prediction = {k: v[k] for k in ("onset", "doubling", "after")}
                    if (
                        key in menus["menu"]
                        or extra.setdefault(key, prediction) != prediction
                    ):
                        raise ValueError("Inconsistent prediction for a proved formula")
            if arm == "control":
                menus["menu_loss"] = menus["menu"] | extra
            elif "qwen" in menus:
                menus["qwen_" + arm] = menus["qwen"] | extra
    return menus


def classify(trials: list, menu: dict) -> dict:
    """Retain missing replies and reassess pairing within each decoding context."""
    data = [r | matched.result(r["pair"], menu) for r in trials if not r["prior"]]
    if not data or {r["arm"] for r in data} != set(competition.CONDITIONS):
        raise ValueError("Missing comparison conditions")
    paired = {k: matched.paired(data, k) for k in competition.CONDITIONS[1:]}
    details = {}
    for arm in competition.CONDITIONS:
        group = [r for r in data if r["arm"] == arm]
        complete = [r for r in group if r["complete"]]
        shuffled = recombine.summarize(complete, menu)["counts"]["feasible_distinct"]
        stats = matched.tally(group)
        if stats["distinct"] != shuffled["observed"]:
            raise ValueError("Inconsistent pair accounting")
        details[arm] = {
            k: stats[k]
            for k in (
                "n",
                "first",
                "either",
                "both",
                "overlap",
                "distinct",
                "slots",
                "unique_pairs",
            )
        } | {"random": shuffled["random_mean"], "best": shuffled["optimal"]}
    return {
        "conditions": details,
        "paired": {k: v["all"]["distinct"] for k, v in paired.items()},
    }


def study(db: dict, trials: list, loss: dict | None) -> dict:
    """The same prompts are rescored. There are no extra independent trials."""
    return {k: classify(trials, choices) for k, choices in libraries(db, loss).items()}
