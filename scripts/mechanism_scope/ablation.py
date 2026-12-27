"""Remove access to an optional hypothesis without reducing the fitting budget."""

from __future__ import annotations

from dataclasses import asdict

from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import balance, interpret, proposals, selection


def provenance(case, fits: dict) -> dict:
    """Recover all generating triggers, including a structure reached two ways."""
    selected = {
        r["option"]["key"] for r in fits.values() if r["option"]["arm"] == "extend"
    }
    if not selected:
        return {}
    b, d, rows = case.brief, case.data, case.rows
    prior = proposals.portfolio(b, case.records)
    bound = case.bound
    needs = interpret.needs(bound)
    result = {k: set() for k in sorted(selected)}
    exclusive = any(
        n.kind == "exclusive_relay" for n in interpret.needs(bound, "strict")
    )
    for c in bound["process"]:
        k = c["kind"]
        if k not in interpret.TRIGGERS:
            continue
        if k == "shared_loss":
            keys = {r["key"] for r in proposals._losses(b, d, c)[0]}
        else:
            adapted = k == "adaptation"
            keys = {r["key"] for r in proposals._feedback(b, d, rows, needs, adapted)}
            for _, _, m, x in prior:
                keys.update(
                    model.key
                    for model, _ in proposals.simplify(b, m, x, c["target"], adapted)
                )
            if adapted and not exclusive:
                specs, _ = balance.shortlist(b, d, c["source"], c["target"])
                keys.update(ids.content_hash(asdict(s)) for _, s, _ in specs)
        for name in keys & selected:
            result[name].add(interpret.identity(c))
    if any(not origins for origins in result.values()):
        raise ValueError("Unattributed revision")
    return {k: [list(row) for row in sorted(v)] for k, v in result.items()}


def slots(fits: dict, scope: dict, origins: dict, paired: bool):
    """Reassign by trigger using the exact same starts and objective blocks."""
    pools = selection.partition(fits, paired)
    hard = {interpret.identity(c) for c in scope["checks"] if c["role"] == "required"}
    selected = []
    assignments = []
    for name in pools["combined"]:
        new = fits[name]["option"]
        old_name = name.replace("extend-", "refit-", 1)
        old = fits[old_name]["option"]
        if new["focus"] != old["focus"] or old["start"] != new["start"]:
            raise ValueError("Unmatched fitting start")
        causes = origins[new["key"]]
        if not causes:
            raise ValueError("Unattributed slot")
        keep = any(tuple(c) in hard for c in causes)
        selected.append(name if keep else old_name)
        assignments.append(
            {
                "revision": name,
                "control": old_name,
                "origins": causes,
                "used": selected[-1],
            }
        )
    if len(set(selected)) != len(pools["control"]):
        raise ValueError("Budget drift")
    return {
        "control": pools["control"],
        "required_only": selected,
        "combined": pools["combined"],
    }, assignments
