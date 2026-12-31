"""Separate retrospective audit of activity-only failures. Training records only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import graph
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import audit, optimize, trials
from scripts.graph_release import locks
from scripts.protected_functions import diagnosis, routes
from scripts.protected_functions import issue as previous

from . import models, solver, study, surgery

PLAN = ids.PROJECT / "docs/PHASE_C_ROBUST_TRANSFER_ACTIVITY.md"
PIN = "28510d9546e414887b7bb1acfd81350be47ae175b912818bfc69e9b47a2b3890"


def inactive(t, model, numeric):
    """The slot had no successful endpoint. Ignore domain- or mesh-failed points."""
    if numeric["result"] is not None:
        return None, ()
    endpoint = min(
        (v for v in numeric["audits"] if "loss" in v),
        key=lambda r: r["loss"],
        default=None,
    )
    if endpoint is None:
        return None, ()
    f = models.build(t.brief, model, None)
    theta = models.allowed(t, f, endpoint["theta"], False)
    if solver.simulate(t, f, theta) != endpoint:
        raise ValueError("Unreproducible rejected checkpoint")
    seed = surgery.Seed(model, endpoint["theta"], None)
    lost = surgery.activation(t, seed, endpoint)
    if not lost or set(endpoint["issues"]) != {"contribution of " + k for k in lost}:
        return None, ()
    return endpoint, tuple(z for z in f.model.z if z in lost)


def _point(t, folder, record, slot):
    row = record["slots"][slot]
    offer = row["initial"]
    if (
        row["slot"] != slot
        or row["source"] != "graph"
        or row["addition"] is not None
        or row["model"] != offer["model"]
    ):
        raise ValueError("Mismatched graph attempt")
    stamp = ids.content_hash(
        {
            "plan": record["registration"],
            "slot": slot,
            "model": row["model"],
            "start": offer["theta"],
            "addition": None,
            "source": "graph",
        }
    )
    numeric = ids.read(folder / "fits" / (stamp + ".json"), row["receipt"])
    if (
        numeric["plan"] != stamp
        or numeric["result"] != row["result"]
        or numeric["work"] != row["work"]
    ):
        raise ValueError("Stale endpoint")
    trials._verify(t, row["model"], None, numeric)
    return inactive(t, row["model"], numeric)


def reduce_one(problem, offer, endpoint, latent):
    """Remove all incident processes and preserve the nominated receiving role."""
    t = problem.data
    original = graph.restore(t.brief, offer["model"])
    link = {
        "source": offer["source"],
        "target": offer["receiver"],
        "index": offer["gain_index"],
        "replaced": offer["drop"],
    }
    seed = surgery.Seed(offer["model"], endpoint["theta"], None, link=link)
    child = surgery.retarget(problem, seed, latent=latent)
    by_target = models.floor(t, seed.model)
    reduced = models.floor(t, child.model)
    if any(reduced[k] > v + 1e-11 for k, v in by_target.items()):
        raise ValueError("Raised a structural error bound")
    graph2 = models.restore(t.brief, child.model)
    surviving = tuple(z for z in original.z if z != latent)
    remap = dict(zip(surviving, graph2.z, strict=True))
    receiver = remap.get(offer["receiver"], offer["receiver"])
    return replace(child, link=child.link | {"target": receiver})


def verdict(problem, offer, seed, result, anchors):
    """Check every earlier protection and the nominated source-to-output path."""
    if not result or result["issues"]:
        return {"admissible": False, "reasons": ["unqualified_fit"], "result": result}
    try:
        review = models.review(problem, seed.model, None, result)
    except optimize.FAILURES as exc:
        return {
            "admissible": False,
            "reasons": ["unqualified_review_" + type(exc).__name__],
            "result": result,
        }
    current = offer | {
        "receiver": seed.link["target"],
        "gain_index": seed.link["index"],
        "model": seed.model,
        "theta": seed.theta,
    }
    record = {"result": result, "review": review, "reasons": []}
    if seed.model["hidden"]:
        return routes.graph_guards(problem.data, current, record, anchors)
    return observed_guards(problem.data, offer["target"], seed, record, anchors)


def observed_guards(t, target, seed, record, anchors):
    """Same route checks after removing the final hidden state.

    The older removal replay only constructs graphs with a latent. Use
    the observed-only builder via the registered reduction's ablation.
    """
    reasons = set()
    checks = {}
    for anchor in anchors:
        check = audit.compare(anchor, record, larger=True)
        checks[anchor["slot"]] = check
        reasons.update(check["reasons"])
    result = record["result"]
    (test,) = solver._ablate(t, seed, result)
    edges = {(e["source"], e["target"]) for e in result["edges"] if e["active"]}
    active = test["active"] and seed.link["target"] in diagnosis.ancestors(
        edges, target
    )
    if not active:
        reasons.add("inactive_added_route")
    if test["gain"] <= 1e-10 or (not test["issues"] and test["loss_change"] <= 1e-12):
        reasons.add("no_demonstrable_contribution")
    deletion = {
        "change": test["loss_change"],
        "issues": test["issues"],
        "active": active,
        "gain": test["gain"],
    }
    return record | {
        "reasons": sorted(reasons),
        "admissible": not reasons,
        "deletion": deletion,
        "comparisons": checks,
    }


def _trial(search, parent, prior, slot, offer, endpoint, latent):
    try:
        smaller = reduce_one(search.problem, offer, endpoint, latent)
    except ValueError as exc:
        return {"latent": latent, "declined": str(exc)}
    problem = search.problem
    t = problem.data
    field = models.build(t.brief, smaller.model, None)
    theta = models.allowed(t, field, smaller.theta, False)
    fixed = solver.simulate(t, field, theta)
    anchors = [*prior, parent]
    first = verdict(problem, offer, smaller, fixed, anchors)
    point, _ = search.trial(slot + "-" + latent, smaller, parent, prior)
    final = verdict(problem, offer, smaller, point["result"], anchors)
    final["reasons"] = sorted(set(final["reasons"]) | set(point["reasons"]))
    final["admissible"] = not final["reasons"]
    return locks.plain(
        {
            "latent": latent,
            "seed": asdict(smaller),
            "fixed": first,
            "refit": final,
            "receipt": point["receipt"],
            "work": point["work"],
            "stamp": point["stamp"],
        }
    )


def inspect_job(j, protected, root, original, prior, origin, verify):
    folder = protected / "fits" / j.name
    tag = prior["extension"]["result"]
    record = p.load(folder / "result.json", tag)
    decision = record["decisions"]["routed"]
    if decision["group"] != "graph":
        return None
    problem, _, parent, keep = study.history(j, protected, original, prior)
    dest = root / "jobs" / j.name
    assignment = p.save(
        dest / "assignment.json",
        {"origin": origin, "source": tag, "job": j.bind()},
        verify=verify,
    )
    search = solver.Search(problem, dest, assignment, verify)
    items = {}
    for slot in decision["slots"]:
        row = record["slots"][slot]
        endpoint, states = _point(problem.data, folder, record, slot)
        items[slot] = {
            "receipt": row["receipt"],
            "failed": row["result"] is None,
            "inactive": list(states),
            "endpoint": endpoint,
            "checks": [
                _trial(search, parent, keep, slot, row["initial"], endpoint, z)
                for z in states
            ],
        }
    obj = {
        "source": tag,
        "assignment": assignment,
        "parent_loss": parent["result"]["loss"],
        "parent_slot": parent["slot"],
        "slots": items,
    }
    pin = p.save(dest / "result.json", obj, verify=verify)
    return obj | {"tag": pin}


def summarize(jobs):
    totals = Counter()
    failed = Counter()
    for j in jobs.values():
        totals["assignments"] += 1
        if not j:
            continue
        totals["graph_assignments"] += 1
        any_fixed = any_refit = False
        for row in j["slots"].values():
            totals["slots"] += 1
            totals["unqualified"] += row["failed"]
            totals["eligible_endpoints"] += bool(row["inactive"])
            for item in row["checks"]:
                totals["deletions"] += 1
                if "declined" in item:
                    failed[item["declined"]] += 1
                    continue
                totals["allowed"] += 1
                totals["calls"] += item["work"]["calls"]
                totals["audits"] += item["work"]["audits"]
                totals["fixed_pass"] += item["fixed"]["admissible"]
                totals["refit_pass"] += item["refit"]["admissible"]
                any_fixed |= item["fixed"]["admissible"]
                any_refit |= item["refit"]["admissible"]
        totals["jobs_fixed"] += any_fixed
        totals["jobs_refit"] += any_refit
    return {"counts": dict(totals), "declined": dict(failed)}


def run(
    panel: Path, reference: Path, protected: Path, root: Path, pin: str, *, verify=False
):
    if ids.sha(PLAN) != PIN or any(
        root.resolve().is_relative_to(v.resolve())
        for v in (panel, reference, protected)
    ):
        raise ValueError("Check registration or use a separate folder")
    prior, original, jobs = previous.load_lock(panel, reference, protected, pin)
    source = {
        "protocol": PIN,
        "prior": pin,
        "code": ids.sha(Path(__file__)),
        "services": study.version(),
    }
    origin = p.save(root / "origin.json", source, verify=verify)
    tasks = [j for j in jobs if j.rep is not None]
    if verify:
        tasks.reverse()
    mapping = {
        j.name: inspect_job(
            j,
            protected,
            root,
            original["jobs"][j.name],
            prior["jobs"][j.name],
            origin,
            verify,
        )
        for j in tasks
    }
    result = summarize(mapping)
    report = {
        "origin": origin,
        "jobs": {k: v and v["tag"] for k, v in mapping.items()},
        **result,
    }
    receipt = p.save(root / "summary.json", report, verify=verify)
    return {"audit": receipt, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("panel", "reference", "protected", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--verify", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
