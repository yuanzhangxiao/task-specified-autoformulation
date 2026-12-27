"""Grade identical realizations before letting any scientific test affect selection."""

from __future__ import annotations

from dataclasses import asdict

from scripts.feedback_paths import integrate
from scripts.graph_release import locks
from scripts.hypothesis_selection import policy
from scripts.joint_construction import decide, panel, replay
from scripts.mechanism_scope import paired

from . import contract, library, pipeline

SETTINGS = {
    "routes": ("main", "routes"),
    "effects": ("main", "effects"),
    "analytic": ("main", "analytic"),
    "reverse": ("reverse", "effects"),
}


def no_conflict(pool: list[policy.Candidate], covered: bool) -> dict:
    """Counterfactual only. Forbid conflicts globally, minimize open clauses.

    Within the best tier use the same near-minimum rule and complexity order.
    No change to the original forecast. Withhold when interpretation is incomplete.
    """
    usable = [c for c in pool if c.findings and c.penalties("protected")[0] == 0]
    missing = min((c.penalties("protected")[1] for c in usable), default=None)
    tier = [c for c in usable if c.penalties("protected")[1] == missing]
    winner = (
        min(policy.band(tier), key=policy.Candidate.simplicity)
        if tier and covered
        else None
    )
    return {
        "covered": covered,
        "feasible": len(usable),
        "min_unresolved": missing,
        "tier": sorted(c.key for c in tier),
        "choice": decide.label(winner, covered) if winner else None,
    }


def _strip(s):
    """Drop all prose and voting history from the bound interpretation."""

    def item(c):
        return {k: c[k] for k in ("source", "target", "kind", "role", "citation")}

    return {
        "formal": s["formal"],
        "inputs": s["inputs"],
        "issues": [True] * len(s["issues"]),
        "coverage": s["coverage"],
        "checks": [item(c) for c in s["checks"]],
        "readings": [item(c) for c in s["readings"] if c["role"] == "optional"],
    }


def _require_unchanged(earlier, revised):
    for key in ("qualified", "band"):
        if earlier[key] != revised[key]:
            raise ValueError("Numerical shortlist changed")
    r1, r2 = earlier["reference"], revised["reference"]
    if any(r1[n] != r2[n] for n in ("key", "loss")):
        raise ValueError("Training comparator changed")
    best = revised["primary"]
    if not best["supported"] and best["key"] != r1["key"]:
        raise ValueError("Partial endorsement displaced the comparator")


def evaluate(b, readings, model, key, loss, cost):
    """Four policies, all using the identical equation, parameters and trajectories."""
    row = {}
    for name, (arm, mode) in SETTINGS.items():
        scope = readings[arm]
        c, opts = pipeline.grade(b, scope, model, key, loss, cost, mode)
        row[name] = c, opts
    return row


def old_evidence(previous, others, name):
    """Log older claims including interpretations that are no longer binding."""
    raw = previous["models"][name]
    cited = previous["reading"]["coverage"]["cited_all_bullets"]
    out = {s: paired.checks(raw[s], cited) for s in ("process", "strict")}
    for stage, data in others.items():
        c = data["models"][name]
        if c["key"] != name or c["loss"] != raw["process"]["loss"]:
            raise ValueError("Changed baseline fit")
        out[stage] = paired.checks(c, data["scope"]["coverage"]["cited_all_bullets"])
    return out


def old_decisions(previous, others):
    r = {"process": previous["groups"]["combined"]}
    for stage, item in others.items():
        if (
            item["previous"] != previous["artifact_sha256"]
            or item["key"] != previous["key"]
            or item["models"].keys() != previous["models"].keys()
        ):
            raise ValueError("Different comparison sets")
        r[stage] = item["groups"]["combined"]
        _require_unchanged(r["process"], r[stage])
    return {
        n: {k: v for k, v in a.items() if k not in ("hypotheses", "frontier")}
        for n, a in r.items()
    }


def compare(k, data: library.Training, arms, others, *, masked=False):
    """Check the fixed winner and full search separately from matched refit controls."""
    g = data.group
    old = g.old
    prior = old_decisions(old, others)
    group = prior["process"]
    if (
        k != g.case.key
        or k != old["key"]
        or len(set(group["qualified"])) != len(group["qualified"])
    ):
        raise ValueError("Different experiment")
    b, rows, d = g.case.brief, g.case.rows, g.case.data
    scopes = {a: arms[a][k.split("/")[0]] for a in contract.ARMS}
    if masked:
        b, rows = replay.rename(b, rows)
        d = integrate.Data.prepare(b, rows)
        scopes = {a: _strip(r) for a, r in scopes.items()}
    readings = {a: pipeline.bind(s, b) for a, s in scopes.items()}
    probes = {
        atom
        for needs, extras, _ in readings.values()
        for atom in ([p for p, _, _ in needs] + extras)
    }
    models = {}
    pools = {n: {} for n in SETTINGS}
    for name in sorted(old["models"], reverse=masked):
        original = panel.candidate(old["models"][name]["process"])
        m, cost = data.archived(name, b, rows, d, probes)
        if (
            tuple(cost) != original.cost
            or original.key != name
            or (name != "parent" and g.fits[name]["result"]["loss"] != original.loss)
        ):
            raise ValueError("Changed training loss or cost")
        variants = evaluate(b, scopes, m, name, original.loss, original.cost)
        record = {
            "signature": data.observed[name]["signature"],
            "witness": library.witness(m),
            "loss": original.loss,
            "cost": original.cost,
            "earlier": old_evidence(old, others, name),
            "cases": {},
        }
        for n, (c, opts) in variants.items():
            covered = readings[SETTINGS[n][0]][2]
            pools[n][name] = c
            record["cases"][n] = {
                **paired.checks(asdict(c), covered),
                "checks": c.findings,
                "optional": opts,
            }
        models[name] = record
    policies = {}
    for n, items in pools.items():
        covered = readings[SETTINGS[n][0]][2]
        pool = [items[t] for t in group["qualified"]]
        if masked:
            pool.reverse()
        choice = pipeline.select(pool, covered)
        _require_unchanged(group, choice)
        policies[n] = choice | {"covered": covered}
    return locks.plain(
        {
            "key": k,
            "original": group["primary"]["key"],
            "earlier": prior,
            "models": models,
            "selection": policies,
            "counterfactual": no_conflict(
                [pools["effects"][s] for s in group["qualified"]], readings["main"][2]
            ),
        }
    )
