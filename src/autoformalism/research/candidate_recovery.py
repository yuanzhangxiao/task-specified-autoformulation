"""Continue two original training starts without changing the candidate graph."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import candidate_fitting as api
from autoformalism.research import fit_information, fit_protection
from autoformalism.research import fit_recovery_affine as affine
from autoformalism.research import fit_recovery_protected as protection
from autoformalism.research import fit_recovery_reductions as reductions
from autoformalism.research import fit_recovery_search as solver
from autoformalism.research import fit_recovery_stopping as stop
from autoformalism.staged_topology import content_hash

STEPS = 4
POOLED = (400, 240)
GRIDS = (4, 8, 16)
BLOCK, JOINT, CONFIRM = 160, 480, 240
PROTOCOL = "training-candidate-recovery-1"


def pending(source: Path) -> tuple[str, list[str]]:
    """Only resume training-only candidates explicitly left open by the fitter."""
    summary = sealed_read(source / "summary.json")
    plan = sealed_read(source / "plan.json")
    labels = [r["id"] for r in summary["rows"] if r["decision"] == "continue_fit"]
    if (
        summary["plan"] != plan["artifact_sha256"]
        or summary["training_only"] is not True
        or len(set(labels)) != len(labels)
        or not labels
    ):
        raise ValueError("Invalid or empty training recovery intake")
    return summary["artifact_sha256"], labels


def load(source: Path, label: str) -> tuple[api._Engine, dict, dict]:
    """Bind a checkpoint to its sealed plan, graph and training observations."""
    task, number = label.rsplit("-", 1)
    plan = sealed_read(source / "plan.json")
    if (
        task not in plan["intake"]
        or not task.isascii()
        or not task.replace("-", "").isalnum()
        or not number.isdecimal()
    ):
        raise ValueError("Unknown candidate")
    packet = sealed_read(source / f"{task}-input.json")
    packet.pop("artifact_sha256")
    if content_hash(packet) != plan["intake"][task]:
        raise ValueError("Changed training packet")
    c, s, t = packet["contract"], packet["candidates"][int(number)], packet["train"]
    data = sealed_read(source / f"{label}.json")
    r = data["result"]
    if (
        data["upstream"]
        != content_hash([plan["artifact_sha256"], task, int(number), s])
        or r["input_sha256"] != content_hash([c, s, t])
        or r["decision"]["action"] != "continue_fit"
        or r["fit"] is None
        or len(r["starts"]) != 2
    ):
        raise ValueError("Expected an unresolved two-start training fit")
    support = api.analyze_support(c, s, t)
    if support != r["support"]:
        raise ValueError("Changed training support")
    e = api._Engine(c, s, t, support, r["seed"])
    e.set_resolution(STEPS)
    proofs = reductions.inactive(e)
    for k in proofs:
        e.free[e.keys.index(k)] = False
    return e, r, proofs


def restore(e: api._Engine, p: dict, proofs: dict) -> dict:
    """Set only certified inactive gains to their declared values."""
    result = p | {k: e.formula["parameters"][k] for k in proofs}
    if p != result:
        before, after = [e.model.run(e.records, e.vector(u)) for u in (p, result)]
        if any(
            not np.array_equal(x, y)
            for a, b in zip(before, after, strict=True)
            for x, y in zip(a, b, strict=True)
        ):
            raise ValueError("Inactive gain changed the training replay")
    return result


def seeds(e: api._Engine, r: dict, proofs: dict) -> list[dict]:
    """Recover a missing branch from its own declaration, never the other fit."""
    saved = {
        a["start"]: a["parameters"]
        for a in r["attempts"]
        if a["stage"] == "pooled" and a["parameters"] is not None
    }
    seeds = []
    for i, raw in enumerate(r["starts"]):
        p = restore(e, saved.get(i, raw), proofs)
        for j in range(9):
            x = e.vector(p)
            x[e.free] *= 0.5**j
            trial = dict(zip(e.keys, x.tolist(), strict=True))
            if e.replay({"parameters": trial}) is not None:
                seeds.append(
                    {
                        "start": i,
                        "source": "pooled" if i in saved else "original",
                        "halvings": j,
                        "parameters": trial,
                    }
                )
                break
        else:
            raise ValueError("No admissible start on independent backoff path")
    return seeds


def pooled(e: api._Engine, seed: dict, save) -> list[dict]:
    """Restart only a budget-limited branch, retaining its own best point."""
    runs = []
    p = seed["parameters"]
    for n, budget in enumerate(POOLED):

        def solve(p=p, budget=budget):
            return solver.recover(e, p, budget=budget)

        result = save(
            f"pooled-{e.substeps}-{seed['start']}-{n}",
            [seed, p, budget, e.substeps],
            solve,
        )
        runs.append(result)
        if (
            result["stop"] != "budget"
            or result["parameters"] is None
            or result["parameters"] == p
        ):
            break
        p = result["parameters"]
    return runs


def _unresolved(e: api._Engine, shot: dict) -> bool:
    """Trigger paired refinement on the same gate used at final acceptance."""
    replay = e.replay({"parameters": shot["parameters"]})
    if not replay or replay[1]["features"]["grid_gap"] > stop.TOL["grid_sd"]:
        return True
    fine = stop.score(e, stop.matrix(e, replay[1]["curves"]))
    return not stop.close(fine, shot["objective"])


def _record(e, stage, i, seed, runs, anchor, challenge=None):
    """Recompute both objectives at the retained point on independent forecasts."""
    shot = runs[-1]
    record = shot | {
        "stage": stage,
        "start": i,
        "steps": e.substeps,
        "seed_hash": content_hash(seed),
        "calls": sum(a["calls"] for a in runs),
        "runs": runs,
    }
    checked = e.replay(record)
    if checked is None:
        return record
    fit, replay = checked
    curves = replay["curves"]
    report = api._describe(e, fit, replay)
    fine = stop.matrix(e, curves)
    coarse = np.concatenate(
        [y for y, _ in e.model.run(e.records, e.vector(fit["parameters"]))], axis=1
    )
    search = challenge if stage in ("rare_block", "joint") else None
    loss = stop.score(e, fine, search)
    coarse_loss = stop.score(e, coarse, search)
    problems = fit_protection.violations(anchor, report)
    for old, new in zip(
        anchor["contrasts"]["pairs"], report["contrasts"]["pairs"], strict=True
    ):
        if (
            old["mandatory"]
            and old["informative"]
            and any(
                v > cap + 1e-8
                for v, cap in zip(
                    protection.measures(new), protection.bounds(old), strict=True
                )
            )
        ):
            problems.append(f"rare/{old['driver']}/{old['target']}")
    grid_ok = report["grid_gap"] <= stop.TOL["grid_sd"] and stop.close(
        loss, coarse_loss
    )
    return record | {
        "report": report,
        "curves": curves,
        "loss": loss,
        "coarse_loss": coarse_loss,
        "criterion": stop.score(e, fine, challenge),
        "violations": sorted(set(problems)),
        "eligible": not problems and grid_ok,
    }


def _pair_trials(e, seed_list, anchor, challenge, save):
    """Release all gains after a short restricted search on the rare input."""
    rare = seed_list["rare"]
    b = protection.rare_block(e, anchor, rare)
    trials = []
    active = []
    warm = anchor["fit"]["parameters"]
    if b is not None:
        active = [k for k, f in zip(b.keys, b.free, strict=True) if f]
        block = protection.guarded(b, anchor, rare, BLOCK)
        changed = b.start.copy()
        changed[b.free] -= 0.2 * np.maximum(np.abs(changed[b.free]), b.units[b.free])
        for i, p in enumerate([warm, dict(zip(e.keys, changed.tolist(), strict=True))]):
            result = save(f"block-{i}", [active, p, BLOCK], partial(block.run, p))
            trials.append(_record(e, "rare_block", i, p, [result], anchor, challenge))
        allowed = [a for a in trials if a.get("eligible")]
        if allowed:
            warm = min(allowed, key=lambda a: a["criterion"])["parameters"]
    joint = protection.guarded(e, anchor, rare, JOINT)
    joint.interior = True
    for i, p in enumerate([warm, seed_list["other"]]):
        result = save(f"joint-{i}", [p, JOINT], partial(joint.run, p))
        first = _record(e, "joint", i, p, [result], anchor, challenge)
        # An interior solve can contribute a provisional point but cannot
        # certify the final, ordinary constraints. Both branches must confirm.
        first["terminal_matches"] = False
        if first.get("eligible") and (
            result["success"]
            or (
                result["stop"] == "budget"
                and result["parameters"] != anchor["fit"]["parameters"]
            )
        ):
            # One bounded continuation with the original constraints, including
            # the original anchor. Never compound permissible error increases.
            second = protection.guarded(e, anchor, rare, CONFIRM)
            x = result["parameters"]
            probe = save(f"confirm-{i}", [x, CONFIRM], partial(second.run, x))
            check = _record(e, "joint", i, p, [result, probe], anchor, challenge)
            trend = {
                "initial": first["loss"],
                "next": check.get("loss"),
                "budget": CONFIRM,
                "start_hash": content_hash(x),
                "diagnostic_stop": probe["stop"],
                "eligible": check.get("eligible", False),
            }
            if check.get("eligible") and check["loss"] <= first["loss"] + 1e-10:
                first = check
                first["confirmed_from"] = content_hash(x)
            else:
                first["runs"].append(probe)
                first["calls"] += probe["calls"]
            first["continuation"] = trend
        trials.append(first)
    return active, trials


def _reference(e, r, proofs):
    params = restore(e, r["fit"]["parameters"], proofs)
    pair = e.replay({"parameters": params})
    if pair is None:
        raise ValueError("Saved incumbent no longer passes replay")
    return api._describe(e, *pair), pair[1]["curves"]


def _profile(e, seed_list, save):
    """Refine a certified affine profile if the apparent optimum changes on replay."""
    rounds = []
    for n in GRIDS:
        e.set_resolution(n)
        results = []
        for seed in seed_list:
            i = seed["start"]
            p = seed["parameters"]
            budget = sum(POOLED)
            shot = save(
                f"affine-{n}-{i}",
                [p, n, budget],
                partial(affine.optional, e, p, budget=budget),
            )
            results.append(shot)
        rounds.append(results)
        if all(a["terminal_matches"] for a in results):
            break
    return rounds


def _select(old: dict, attempts: list) -> dict:
    """Prefer a lower common loss with every old safeguard still in force."""
    return min(
        [old] + [a for a in attempts if a.get("eligible")],
        key=lambda a: (
            len(a["report"]["contrasts"]["failures"]),
            a["criterion"],
            a["training_nmse"],
        ),
    )


def _decision(checks, chosen, info):
    """A restricted optimum is never a terminal for the full problem."""
    reasons = []
    for name, check in checks.items():
        if name == "rare_block":
            continue
        if not check["numerical_agreement"]:
            reasons.extend(f"{name}/{s}" for s in check["reasons"])
        if not check["preserved"]:
            reasons.append(f"{name}/safeguards_unconfirmed")
    final = "joint" if "joint" in checks else "pooled"
    if chosen["stage"] != final or not chosen.get("terminal_matches"):
        reasons.append("retained_checkpoint_not_final_terminal")
    if reasons:
        return False, "continue_fit", reasons
    if info["status"] == "unresolved":
        return True, "check_numerics", info["reasons"]
    report = chosen["report"]
    if report["contrasts"]["unresolved"]:
        return True, "insufficient_excitation", report["contrasts"]["unresolved"]
    if report["contrasts"]["failures"]:
        return True, "review_input", report["contrasts"]["failures"]
    if report["reasons"]:
        return True, "review_constraints", report["reasons"]
    return True, "retain", []


def run(e: api._Engine, r: dict, proofs: dict, save) -> dict:
    """Compare on one final grid per graph, preserving every incumbent separately."""
    initial = seeds(e, r, proofs)
    profile = affine._partition(e) is not None
    if profile:
        rounds = _profile(e, initial, save)
        histories = [[stage[i] for stage in rounds] for i in range(2)]
    else:
        histories = [pooled(e, s, save) for s in initial]
        # A grid-sensitive incumbent or terminal triggers paired refinement.
        # Both branches restart from the same independent sources as before.
        original, _ = _reference(e, r, proofs)
        if original["grid_gap"] > 0.1 * stop.TOL["grid_sd"] or any(
            _unresolved(e, h[-1]) for h in histories
        ):
            e.set_resolution(2 * STEPS)
            for seed, h in zip(initial, histories, strict=True):
                h.extend(pooled(e, seed, save))
    anchor, curves = _reference(e, r, proofs)
    rare = r["support"]["rare_events"]
    challenge = None
    if anchor["contrasts"]["strongest_rare_mismatch"]:
        challenge = protection.guarded(e, anchor, rare, JOINT)
    old = {
        "stage": "incumbent",
        "start": r["selected"]["start"],
        "report": anchor,
        "curves": curves,
        "training_nmse": anchor["nmse"],
        "criterion": stop.score(e, stop.matrix(e, curves), challenge),
    }
    attempts = [
        _record(e, "pooled", i, s["parameters"], histories[i], anchor, challenge)
        for i, s in enumerate(initial)
    ]
    active = []
    if challenge is not None:
        other = initial[1 - old["start"]]["parameters"]
        active, trials = _pair_trials(
            e, {"rare": rare, "other": other}, anchor, challenge, save
        )
        attempts += trials
    checks = {}
    for stage in sorted({a["stage"] for a in attempts}):
        group = [a for a in attempts if a["stage"] == stage]
        checks[stage] = stop.assess(e, group, anchor["contrasts"]["pairs"], stage)
    chosen = _select(old, attempts)
    report = chosen["report"]
    info = fit_information.assess(e, report["fit"]["parameters"])
    settled, action, reasons = _decision(checks, chosen, info)
    result = {
        "protocol": PROTOCOL,
        "input_sha256": r["input_sha256"],
        "training_only": True,
        "inactive": proofs,
        "seeds": initial,
        "profiled": profile,
        "steps": e.substeps,
        "rare_block": active,
        "attempts": attempts,
        "checks": checks,
        "before": anchor,
        "selected": {k: chosen[k] for k in ("stage", "start")},
        "fit": report["fit"],
        "report": report,
        "curves": chosen["curves"],
        "nmse": report["nmse"],
        "per_target": report["per_target"],
        "numerical_agreement": settled,
        "stopping": stop.advice(checks, attempts, settled, info),
        "information": info,
        "feedback": api.feedback(e, report, action, []),
    }
    for a in attempts:
        a.pop("curves", None)
    return api._outcome(result, action, reasons)
