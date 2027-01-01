"""Independent menus with shared work exclusively for identical training inputs."""

from __future__ import annotations

from scripts.discovery_llm import protocol as p
from scripts.graph_release import locks
from scripts.robust_transfer import backup, invariant, menu, solver, surgery

from . import catalogue, initial, local, stages, trial
from .intervals import Intervals

ALL = (*local.ARMS, *catalogue.ARMS)


def _base(b, home, reg, numeric, verify):
    runner = solver.Search(b.problem, home / "legacy", reg, verify)
    panel = menu.calculate(runner, b.point, b.keep, compact_only=True)
    catalog = backup.collection(b.problem, b.pool, [*b.keep, b.point])
    original = backup.package(b.problem, b.point, panel, "combined", catalog, numeric)
    pin = p.save(home / "compact.json", panel, verify=verify)
    return local.matched(home, reg, b, panel, numeric, original, verify=verify) | {
        "panel": pin
    }


def _one(b, home, reg, numeric, verify, refine):
    report = local.deploy_joint(home, reg, b, numeric, verify=verify)
    if not refine:
        return report
    plan = p.load(home / "starts.json", report["plan"])
    if not plan["search"]["seeds"]:
        report["arms"]["joint_fine"] = report["arms"]["joint"]
        return report
    reserved = plan["reserved"]
    if reserved is not None:
        runner = solver.Search(b.problem, home / "legacy", reg, True)
        first = runner.trial(
            reserved["slot"], surgery.Seed(**reserved["seed"]), b.point, b.keep
        )[0]
        if local.previous(first) != reserved:
            raise ValueError("Inconsistent reserved direct fit")
        reserved = first
    ev = Intervals(b.problem.data)
    catalog = backup.collection(b.problem, b.pool, [*b.keep, b.point])
    policy, slots = local.select(
        home,
        report["plan"],
        b,
        ev,
        reserved,
        plan["search"]["seeds"],
        catalog,
        numeric,
        fine=True,
        verify=True,
    )
    report["arms"]["joint_fine"] = local.record(
        home, "joint_fine", report["plan"], b, ev, policy, slots, verify=verify
    )
    return report


def _export(home, source, report, save_as, actual, verify):
    if (
        actual == "joint_fine"
        and report["arms"]["joint_fine"] == report["arms"]["joint"]
    ):
        actual = "joint"
    d, m, slots = trial.authenticated(source, report, actual)
    label = home / "models" / (save_as + ".json")
    pin = p.save(label, m, verify=verify)
    selected = m["selected"]
    return {
        "model": pin,
        "sha256": p.sha(label),
        "primary": m["primary"],
        "supported": m["supported"],
        "alternatives": backup.verify(m),
        "factor": selected["result"].get("factor", 1) if selected else 1,
        "evidence": d["evidence"]["decision"],
        "stage": report["arms"][actual],
        "source": actual,
        "work": d["work"],
        "receipts": [v["receipt"] for v in slots],
    }


def calculate(
    problem,
    home,
    registration,
    slate,
    *,
    arms=catalogue.ARMS,
    original=None,
    prior_local=None,
    verify=False,
    turn=None,
    full=True,
    refine=False,
):
    """Charge independent assignments. No policy observes another policy's winner."""
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(catalogue.ARMS):
        raise ValueError("Unknown or duplicated condition")
    if full and (arms != catalogue.ARMS or turn or refine):
        raise ValueError("Expected fixed full comparison")
    if (not full and len(arms) != 1) or (prior_local and (not full or not original)):
        raise ValueError("Unexpected service or history request")
    seal, pools = initial.fit_all(
        problem, home / "initial", registration, slate, arms, original, verify=verify
    )
    # This numerical fallback is a training-only quantity shared by all arms.
    num = invariant.train(problem.data)
    num_pin = p.save(home / "backup.json", locks.plain(num), verify=verify)
    groups = {}
    for arm in arms:
        body = pools[arm]["trials"]
        key = p.digest(body)
        groups.setdefault(key, []).append(arm)
    all_models = {}
    logs = {}
    if prior_local:
        previous, summary = prior_local
        if (
            p.load(previous / "starts.json", summary["plan"])["parent"]
            != summary["routed"]
        ):
            raise ValueError("Different prior local parent")
        trial.summary(previous, summary)
        for label in local.ARMS:
            all_models[label] = _export(home, previous, summary, label, label, verify)
    for key, names in sorted(groups.items(), reverse=verify):
        sub = home / "groups" / key
        path = sub / "late"
        pool = pools[names[0]]
        if any(pool["trials"] != pools[k]["trials"] for k in names):
            raise ValueError("Different eligible pools")
        b, trace = stages.advance(
            problem, sub, pool, registration, prior=original, turn=turn, verify=verify
        )
        tag = p.digest([registration, trace, num_pin])
        include = full and not prior_local and "unchanged" in names
        if include:
            late = _base(b, path, tag, num, verify)
            for label in local.ARMS:
                all_models[label] = _export(home, path, late, label, label, verify)
            trial.summary(path, late)
        else:
            late = _one(b, path, tag, num, verify, refine)
        for arm in names:
            all_models[arm] = _export(
                home, path, late, arm, "joint_fine" if refine else "joint", verify
            )
        logs[key] = {"policies": names, "chain": trace, "local": late}
    if set(all_models) != set(ALL if full else arms):
        raise ValueError("Unaccounted policy")
    body = {
        "registration": registration,
        "inputs": problem.identity,
        "initial": seal,
        "backup": num_pin,
        "groups": logs,
        "models": all_models,
        "prior": p.digest(prior_local[1]) if prior_local else None,
        "uncovered": {
            ln.citation: list(ln.remaining)
            for ln in problem.context.program.lines
            if ln.remaining
        },
        "physical_identity": "unestablished",
    }
    return p.save(home / "case.json", locks.plain(body), verify=verify)
