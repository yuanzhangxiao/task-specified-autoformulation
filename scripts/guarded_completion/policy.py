"""One optional post-pass on the sealed, locally selected completion finalists."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.function_revision import optimize
from scripts.graph_completion import blocks, offers, review, search, selector, trace
from scripts.graph_release import locks
from scripts.information_revision import admission
from scripts.information_revision.intervals import Intervals
from scripts.robust_transfer import backup, models, solver
from scripts.robust_transfer.surgery import Seed
from scripts.verification_feedback import decisions
from scripts.verification_feedback import solver as cache

from . import certificate, gram

PARENT = selector.BASE
PRIOR = "crossfit"
PRIMARY = "guarded"
ARMS = (PARENT, PRIOR, PRIMARY)


def _finalists(problem, folder, pin, expected, structure, full):
    """Read one local scope, never a fitted start or winner of another split."""
    result = p.load(folder / "results.json", pin)
    plan = p.load(folder / "plan.json", result["plan"])
    t = problem.data
    design = p.digest([t.brief.task.model_dump(mode="json"), t.rows])
    if (
        not result["comparable"]
        or plan["design"] != design
        or plan["structure"] != structure
        or plan["anchor"] != backup.name(full)
        or plan["method"] != expected
        or plan["program"] != locks.plain(asdict(problem.context.program))
        or plan["limits"] != locks.plain([asdict(v) for v in problem.context.limits])
    ):
        raise ValueError("Inconsistent local parent, data, obligations or method")
    points = {}
    for kind in (offers.CONTROL, *offers.REPLACE):
        slot = result["choices"][kind]
        if slot is None:
            points[kind] = None
            continue
        start, endpoint = slot.split(".")
        if not start.startswith(kind + "-") or not start[len(kind) + 1 :].isdigit():
            raise ValueError("Malformed nomination")
        record = p.load(folder / "slots" / (start + ".json"), result["slots"][start])
        q = record["endpoints"][int(endpoint)]
        if (
            record["plan"] != result["plan"]
            or q["source"] != kind
            or q["slot"] != slot
            or q["rejected"]
            or not q.get("admissible", True)
        ):
            raise ValueError("Different or ineligible local winner")
        points[kind] = q
    return points, design


def preserve(problem, ev, seed, trial, incumbent):
    """Keep the archived trajectory, interpretation, and accuracy protections."""
    current = incumbent["result"]
    reasons = []
    attempts = [incumbent]
    if (factor := trial["result"].get("factor", 1)) > 1:
        attempts.append(admission._fine_prior(problem, incumbent, factor))
    for a in attempts:
        check = admission.external(problem, ev, seed, trial, a, main=False)
        reasons.extend(check["lost"])
    if trial["result"]["loss"] > decisions.ceiling(current["loss"]):
        reasons.append("mean_regression")
    for a, b in zip(
        incumbent["response"]["whole"]["pairs"],
        trial["response"]["whole"]["pairs"],
        strict=True,
    ):
        if (
            a["energy_recovered"] > 0
            and a["same_direction"]
            and not b["same_direction"]
        ):
            reasons.append("lost_successful_direction")
    return sorted(set(reasons))


def _qualify(problem, ev, d, q, offer, old, comparison, baseline):
    if q["rejected"]:
        return
    q["boundary"] = certificate.assess(ev.t, q)
    if not q["boundary"]["verified"]:
        q.update(reasons=["unverified_boundary"], admissible=False)
        return
    if old is None:
        return
    q.update(review.audit(problem, ev, d, old, baseline, q, offer))
    if not q["admissible"]:
        return
    try:
        issues = preserve(problem, ev, offer.seed, q, comparison)
    except optimize.FAILURES as exc:
        issues = ["unresolved_" + type(exc).__name__]
    if issues:
        q.update(reasons=["prior_" + x for x in issues], admissible=False)


def _fit(t, ev, offer, groups, where, key, verify):
    fit = cache.cached(where, key, lambda: gram.solve(ev, offer, groups), verify=verify)
    if fit["plan"] != key:
        raise ValueError("Different constrained fit")
    solver._check(t, offer.seed, fit)
    return fit


def local(
    problem,
    prior,
    src_pin,
    src_method,
    structure,
    where,
    store,
    method,
    *,
    old=None,
    comparison=None,
    verify=False,
):
    if (old is None) != (comparison is None):
        raise ValueError("Need both full-data comparisons or neither")
    endpoints, design = _finalists(problem, prior, src_pin, src_method, structure, old)
    t = problem.data
    ev = Intervals(t)
    if ev.impossible or ev.errors or t.noisy:
        raise ValueError("Clean training was required")
    d = trace.diagnose(ev, structure)
    if not d.gaps:
        raise ValueError("Inconsistent activation")
    original = models.restore(t.brief, structure)
    baseline = review.signal(ev, d, old) if old else None
    init = p.save(
        where / "plan.json",
        {
            "design": design,
            "method": method,
            "source": src_pin,
            "incumbent": backup.name(comparison),
            "parent": backup.name(old),
        },
        verify=verify,
    )
    chosen = dict.fromkeys(search.KINDS)
    chosen[offers.CONTROL] = endpoints[offers.CONTROL]
    receipts = {}
    summary = []
    for kind in offers.REPLACE:
        init_point = endpoints[kind]
        info = {
            "plan": init,
            "kind": kind,
            "initial": backup.name(init_point),
            "endpoints": [],
            "status": "no_finalist",
        }
        rows = []
        if init_point:
            prior_cert = certificate.assess(t, init_point)
            info["before"] = prior_cert
            if prior_cert["verified"]:
                offer = offers.Offer(
                    kind, Seed.parent(init_point), init_point["result"]["loss"]
                )
                rows = [init_point.copy()]
                info["status"] = "reused"
            else:
                try:
                    offer, groups, erase = gram.proposal(t, init_point)
                    if why := offers.valid(
                        problem, ev, original, models.restore(t.brief, offer.seed.model)
                    ):
                        raise ValueError(why)
                except (ValueError, ArithmeticError) as exc:
                    info.update(status="outside", reason=str(exc))
                else:
                    stamp = p.digest(
                        [
                            method,
                            design,
                            offer.stamp,
                            locks.plain([asdict(b) for b in groups]),
                        ]
                    )
                    fit = _fit(t, ev, offer, groups, store, stamp, verify)
                    info.update(
                        status="attempted",
                        zeroed=erase,
                        stamp=stamp,
                        fit=fit[p.SEAL],
                        outcome=fit["status"],
                        work=fit["work"],
                        offer=asdict(offer),
                    )
                    rows = [
                        review.point(problem, offer, v, f"{kind}-guard.{i}")
                        for i, v in enumerate(fit["audits"])
                    ]
        for q in rows:
            _qualify(problem, ev, d, q, offer, old, comparison, baseline)
        info["endpoints"] = rows
        choices = [q for q in rows if not q["rejected"] and q.get("admissible", True)]
        chosen[kind] = search.pick(problem, choices)
        info["choice"] = backup.name(chosen[kind])
        receipts[kind] = p.save(
            where / (kind + ".json"), locks.plain(info), verify=verify
        )
        work = info.get("work", {})
        summary.append(
            {
                "slots": int("work" in info),
                "calls": work.get("calls", 0),
                "unstable": work.get("unstable", 0),
                "audits": work.get("audits", 0),
                "refinements": sum(q["refinements"] for q in rows) if work else 0,
                "reviews": sum("review" in q for q in rows) if work else 0,
                "ablations": sum("removal" in q for q in rows),
            }
        )
    totals = search.totals(summary)
    result = {"plan": init, "receipts": receipts, "work": totals, "comparable": True}
    result["result"] = p.save(where / "results.json", result, verify=verify)
    return chosen, result


def compare(
    problem,
    previous: Path,
    record,
    src_method,
    parent,
    incumbent,
    where: Path,
    store: Path,
    method: str,
    *,
    verify=False,
):
    """Use the same training-only rule on each complete service, or abstain."""
    backup.verify(parent)
    backup.verify(incumbent)
    winner = record["winners"][PRIOR]
    before = incumbent["selected"]
    stats = {
        "method": method,
        "original": p.digest(parent),
        "incumbent": p.digest(incumbent),
        "work": search.totals([]),
        "new_certificate": False,
    }
    if not winner:
        if incumbent != parent:
            raise ValueError("Undisclosed replacement")
        return incumbent, stats | {"action": "unchanged_service"}
    if (
        record["action"] != "complete"
        or record["incumbent"] != p.digest(parent)
        or before["slot"] != winner["slot"]
        or before["source"] != winner["method"]
    ):
        raise ValueError("Mismatched completion")
    stats["certificate"] = certificate.assess(problem.data, before)
    if stats["certificate"]["verified"]:
        return incumbent, stats | {"action": "already_verified"}
    if stats["certificate"]["reason"] != "unproved_source":
        return incumbent, stats | {"action": stats["certificate"]["reason"]}
    splits = blocks.assignment(problem.data)
    reg = p.load(previous / "splits.json", record["registration"])
    if (
        len(splits) != 3
        or reg["splits"] != locks.plain([asdict(z) for z in splits])
        or reg["method"] != src_method
    ):
        raise ValueError("Changed grouping")
    old = parent["selected"]
    structure = old["model"]
    comparisons = []
    for j, (split, meta) in enumerate(zip(splits, record["folds"], strict=True)):
        part = blocks.complement(problem, split)
        label = f"fold-{j}"
        folder = where / label
        local_models, info = local(
            part,
            previous / label,
            meta["result"],
            src_method,
            structure,
            folder,
            store,
            method,
            verify=verify,
        )
        questions = [inputs(problem.data.rows[k]) for k in split.omit]
        forecasts = selector.predictions(part.data, local_models, questions)
        pin = p.save(
            folder / "omitted.json",
            {"result": info["result"], "questions": questions, "forecasts": forecasts},
            verify=verify,
        )
        errors = selector.measure(part.data, split.omit, problem.data.rows, forecasts)
        if errors[offers.CONTROL] != meta["scores"][offers.CONTROL]:
            raise ValueError("Restarted baseline differs")
        comparisons.append(info | {"scores": errors, "forecasts": pin})
    cv, summary = selector.predictive(comparisons)
    options, full = local(
        problem,
        previous / "full",
        record["full"]["result"],
        src_method,
        structure,
        where / "full",
        store,
        method,
        old=old,
        comparison=before,
        verify=verify,
    )
    point = search.pick(
        problem, [v for k, v in options.items() if v and k in cv], criterion=cv
    )
    totals = search.totals([f["work"] for f in [*comparisons, full]])
    if (
        totals["slots"] > 4 * len(offers.REPLACE)
        or totals["calls"] > totals["slots"] * optimize.LIMIT
    ):
        raise ArithmeticError("Guarded budget overrun")
    result = review.package(problem, incumbent, point)
    if point:
        if not point["boundary"]["verified"] or not backup.protects(before, point):
            raise ArithmeticError("Unqualified boundary replacement")
        stats.update(new_certificate=True, selected=point["source"])
    stats.update(
        action="qualified" if point else "no_qualified_guard",
        folds=comparisons,
        full=full,
        eligible=cv,
        comparison=summary,
        work=totals,
    )
    return result, locks.plain(stats)
