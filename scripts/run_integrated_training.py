"""Run the Phase C construction, fitting and revision policy on public training only."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import (
    adaptive_fitting,
    candidate_fitting,
    fit_contrasts,
    fit_progress,
    integrated_forecast,
    integrated_recovery,
    integrated_roster,
    integrated_specification,
    joint_construction,
    prose_reader,
    specification_revision,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import fitting_intake as intake
from scripts import guarded_response, training_actions
from scripts import integrated_revision as edits
from scripts import run_public_cstr_discovery as storage


def _policy(
    limit: int, calls: int, *, joint: bool = False, guarded: bool = False
) -> dict:
    if type(limit) is not int or not 1 <= limit <= 24:
        raise ValueError("Expected 1 to 24 parents")
    if type(calls) is not int or not 6 <= calls <= 1500:
        raise ValueError("Expected 6 to 1500 calls per start")
    policy = {
        "protocol": "integrated-training-1",
        "max_parents": limit,
        "seed": 100,
        "calls_per_start": calls,
        "retry_calls_per_start": min(500, calls),
        "max_revision_rounds": 1,
        "max_trials_per_parent": edits.MAX_TRIALS,
        "selection": ["nmse", "parameters", "id"],
        "specification_changes": False,
        "training_only": True,
    }
    if joint or guarded:
        policy.update(protocol="joint-training-1", joint=True)
    if guarded:
        policy.update(
            protocol="guarded-joint-training-1",
            guarded=True,
            action_protocol=training_actions.PROTOCOL,
            probe_calls_per_start=min(120, calls),
            max_probe_arms=2,
        )
    if adaptive_fitting.enabled():
        policy["adaptive_fitting"] = adaptive_fitting.POLICY
    return policy


def _identity() -> dict:
    scripts = (
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (
                storage,
                intake,
                intake.public,
                edits,
                edits.policy,
                edits.score,
                guarded_response,
                guarded_response.control,
                training_actions,
            )
        ],
    )
    return {
        "src": _source_identity(),
        "runtime": _runtime(),
        "entrypoints": {p.name: content_hash(p.read_text()) for p in scripts},
    }


def _input(task: str, omit: list[str]) -> tuple[str, list[dict], dict]:
    public = intake.public.PUBLIC
    name = intake.TASKS.get(task, task)
    root = public / name
    if (
        not name.startswith("phase_c_")
        or not name.isidentifier()
        or root.is_symlink()
        or not root.is_dir()
    ):
        raise ValueError("Unknown public task")
    text = (root / "proposer_prompt.txt").read_text()
    data = intake.public.events(root, "train")
    if len(set(omit)) != len(omit) or set(omit) - {r["trajectory_id"] for r in data}:
        raise ValueError("Unknown or duplicate omitted training event")
    rows = sorted(
        (r for r in data if r["trajectory_id"] not in omit),
        key=lambda r: r["trajectory_id"],
    )
    if len(rows) < 2:
        raise ValueError("Require at least two training events")
    solver._rows(rows, "train")
    return (
        text,
        rows,
        {
            "release": name,
            "prompt_sha256": content_hash(text),
            "fold_sha256": content_hash(rows),
            "omitted": sorted(omit),
            "events": [r["trajectory_id"] for r in rows],
        },
    )


def _fit(
    root: Path, label: str, pin: str, packet: dict, spec: dict, policy: dict
) -> tuple[dict, dict]:
    expected = adaptive_fitting.POLICY if adaptive_fitting.enabled() else None
    if policy.get("adaptive_fitting") != expected:
        raise ValueError("Adaptive fitting mode differs from the registered policy")
    progress = "progress_fitting" in policy
    if progress and (
        expected is not None or policy["progress_fitting"] != fit_progress.POLICY
    ):
        raise ValueError("Different or conflicting progress policy")
    primary = policy["calls_per_start"]
    reserve = policy["retry_calls_per_start"]
    total = primary + reserve
    c, train = packet["contract"], packet["train"]
    if integrated_roster.forbidden_uses(c, spec):
        raise ValueError("Unscreened forbidden input")
    print("Training or verifying", label, flush=True)
    key = content_hash([pin, label, c, spec, train, policy])
    original = storage.checkpoint(
        root / "fits",
        label,
        key,
        partial(
            candidate_fitting.fit_candidate,
            c,
            spec,
            train,
            calls_per_start=total if progress else primary,
            seed=policy["seed"],
            guarded=policy.get("guarded", False),
            **({"progress_reserve": reserve} if progress else {}),
        ),
    )
    retry = storage.checkpoint(
        root / "recovery",
        label,
        content_hash([key, original]),
        partial(
            integrated_recovery.retry,
            c,
            spec,
            train,
            original,
            calls_per_start=policy["retry_calls_per_start"],
        ),
    )
    if retry["parent_sha256"] != content_hash(original):
        raise ValueError("Changed recovery parent")
    chosen = retry["result"] if retry["status"] == "recovered" else original
    if chosen.get("guarded", False) != policy.get("guarded", False):
        raise ValueError("Fitting safeguards differ from training policy")
    reasons = integrated_forecast.admit(c, train, spec, chosen)
    if not reasons and "responses" in packet:
        reasons = joint_construction.check(packet["responses"], spec, train, chosen)
    calls = original["search_calls"] + retry["search_calls"]
    if progress:
        progress_record = fit_progress.account(original, retry, primary, reserve)
    elif original["search_calls"] > 2 * primary or retry["search_calls"] > 2 * reserve:
        raise ValueError("Search exceeded the registered budget")
    return chosen, {
        "id": label,
        "spec_sha256": content_hash(spec),
        "original_sha256": content_hash(original),
        "recovery_sha256": content_hash(retry),
        "action": chosen["decision"]["action"],
        "initial_action": original["decision"]["action"],
        "recovery": retry["status"],
        "retry_reason": retry["reason"],
        "reasons": chosen["decision"]["reasons"],
        "admission": reasons,
        "parameters": len(spec["formula"]["parameters"]),
        "nmse": chosen["nmse"],
        "numerical_agreement": chosen["numerical_agreement"],
        "search_calls": calls,
        "retry_calls": retry["search_calls"],
        **({"progress": progress_record} if progress else {}),
        "sensitivity_calls": (original["information"] or {}).get("calls", 0)
        + retry["information_calls"],
        "information": (chosen["information"] or {}).get("status"),
        "structural_error": chosen["feedback"]["structural_error"],
        "next_step": chosen["feedback"]["next_step"],
    }


def _menu(
    packet: dict,
    spec: dict,
    parent: dict,
    probe_dir: Path | None = None,
    budget: int = 0,
) -> dict:
    menu = edits.propose(packet, spec, parent)
    if probe_dir is not None and menu["kind"] == "none":
        alternative = guarded_response.investigate(
            probe_dir, packet, spec, parent, budget
        )
        if alternative:
            menu = alternative
    removed = []
    eligible = []
    for proposal in menu["proposals"]:
        names = integrated_roster.forbidden_uses(packet["contract"], proposal["spec"])
        if names:
            removed.append({"name": proposal["name"], "forbidden": names})
        else:
            eligible.append(proposal)
    if len(eligible) > edits.MAX_TRIALS:
        raise ValueError("Unexpected revision list size")
    return menu | {"proposals": eligible, "forbidden_exclusions": removed}


def _lineage(root, packet, policy, locked, entry, menu):
    """Evaluate one round. Keep diagnostic-only search results outside the pool."""
    spec, parent, origin = entry
    trials = []
    records = {}
    for i, option in enumerate(menu["proposals"]):
        label = f"{origin['id']}-r{i:02d}"
        child = option["spec"]
        trial, row = _fit(root, label, locked, packet, child, policy)
        audit = edits.compare(packet, spec, parent, menu, option, trial)
        audit["reasons"] = sorted(set(audit["reasons"] + row["admission"]))
        trials.append(
            row
            | {
                "name": option["name"],
                "audit": audit,
                "added": row["parameters"] - origin["parameters"],
            }
        )
        records[label] = (child, trial, row)
    decision = edits.score.choice(parent, trials)
    chosen = records.get(decision["selected"])
    if not origin["admission"] and (not chosen or origin["nmse"] <= chosen[2]["nmse"]):
        chosen = entry
    return chosen, {
        "parent": origin,
        "revision": menu["kind"],
        "reason": menu["reason"],
        "trials": trials,
        "eligible": chosen[2]["id"] if chosen else None,
        **(
            {"probe_calls": menu.get("search_calls", 0)}
            if policy.get("guarded")
            else {}
        ),
    }


def _pipeline(
    root: Path, manifest: dict, text: str, train: list[dict]
) -> tuple[dict, dict]:
    """Seal all parents and revision proposals before running any child."""
    policy = manifest["policy"]
    key = manifest["artifact_sha256"]
    read = prose_reader.incumbent(text, train)
    if read is None:
        return {"status": "abstained", "reason": "unsupported_interpretation"}, {}
    reader, contract = read
    screen = integrated_specification.assess(contract, train)
    packet = {"contract": contract, "train": train}
    intake_record = sealed_write(
        root / "intake.json",
        {
            "plan": key,
            "reader": reader,
            "contract": contract,
            "screen": screen,
        },
    )
    basic = {
        "intake": intake_record["artifact_sha256"],
        "reader": reader,
        "screen": screen["status"],
        "screen_reasons": screen["reasons"],
    }
    if screen["status"] == "conflict":
        return basic | {
            "status": "abstained",
            "reason": "review_specification_or_data",
        }, {}
    unsupported = sorted(
        t
        for t in contract["targets"]
        if contract.get("target_domains", {}).get(t) not in ("positive", "nonnegative")
    )
    if unsupported:
        return basic | {
            "status": "abstained",
            "reason": "unsupported_target_domain",
            "targets": unsupported,
        }, {}
    make_roster = partial(
        integrated_roster.generate, contract, train, policy["max_parents"]
    )
    if policy.get("joint"):
        if screen["initialization"] not in specification_revision.SHARED:
            return basic | {
                "status": "abstained",
                "reason": "unsupported_preparation",
            }, {}
        if policy.get("guarded"):
            packet["guarded"] = True
            schedule = fit_contrasts.opportunities(contract, train)
            basic["input_opportunities"] = schedule
            if schedule["blockers"]:
                return basic | {
                    "status": "abstained",
                    "reason": "insufficient_input_evidence",
                }, {}
        responses = joint_construction.requests(contract, train, screen)
        packet["responses"] = responses
        basic["required_effects"] = responses["required"]
        basic["unconfirmed_inputs"] = responses["open_inputs"]
        make_roster = partial(
            joint_construction.generate, responses, train, policy["max_parents"]
        )
    roster = storage.checkpoint(
        root,
        "roster",
        basic["intake"],
        make_roster,
    )
    specs = roster["candidates"]
    if len(specs) > policy["max_parents"] or len(roster["provenance"]) != len(specs):
        raise ValueError("Invalid roster")
    parents = []
    pin = content_hash([basic["intake"], roster])
    for i, (spec, meta) in enumerate(zip(specs, roster["provenance"], strict=True)):
        if meta["spec_sha256"] != content_hash(spec):
            raise ValueError("Candidate identity changed")
        result, row = _fit(root, f"p{i:02d}", pin, packet, spec, policy)
        parents.append((spec, result, row))
    menus = {}
    for spec, parent, row in parents:
        menus[row["id"]] = storage.checkpoint(
            root / "menus",
            row["id"],
            content_hash([pin, row]),
            partial(
                _menu,
                packet,
                spec,
                parent,
                root / "probes" / row["id"] if policy.get("guarded") else None,
                policy.get("probe_calls_per_start", 0),
            ),
        )
    locked = sealed_write(
        root / "menu.json",
        {
            "roster": pin,
            "parents": [p[2] for p in parents],
            "menus": {name: content_hash(m) for name, m in menus.items()},
        },
    )["artifact_sha256"]
    finalists = []
    branches = []
    for item in parents:
        chosen, branch = _lineage(
            root, packet, policy, locked, item, menus[item[2]["id"]]
        )
        branches.append(branch)
        if chosen:
            finalists.append(chosen)
    detail = basic | {"menu": locked, "branches": branches}
    if not finalists:
        reason = "no_eligible_fit" if parents else "no_eligible_graph"
        return detail | {"status": "abstained", "reason": reason}, {}
    spec, result, row = min(
        finalists, key=lambda item: tuple(item[2][k] for k in policy["selection"])
    )
    events = [integrated_forecast.inputs(r) for r in train]
    model = {
        "status": "selected",
        "id": row["id"],
        "spec": spec,
        "fit": result["fit"],
        "contract": contract,
        "plan": key,
        "menu": locked,
        "layout": {k: sorted(v) for k, v in events[0].items() if k != "time"},
    }
    if policy.get("guarded"):
        model["guarded"] = True
    model["artifact_sha256"] = content_hash(model)
    predicted = integrated_forecast.predict(model, events)
    if predicted != [r["predicted"] for r in result["curves"]]:
        raise ValueError("Initial-only replay differs from training")
    return detail | {
        "status": "selected",
        "id": row["id"],
        "nmse": row["nmse"],
        "prediction_sha256": content_hash(predicted),
        "model": model["artifact_sha256"],
    }, model


def run(
    root: Path,
    task: str,
    *,
    limit: int = 2,
    calls: int = 1500,
    omit: tuple[str, ...] = (),
    joint: bool = False,
    guarded: bool = False,
) -> dict:
    """Write one immutable task decision, with resumable fitting and replay."""
    policy = _policy(limit, calls, joint=joint, guarded=guarded)
    with _lock(root):
        prompt, train, data = _input(task, list(omit))
        plan = {"policy": policy, "input": data, "code": _identity()}
        manifest = sealed_write(root / "plan.json", plan)
        decision, model = _pipeline(root, manifest, prompt, train)
        if _identity() != plan["code"] or _input(task, list(omit))[2] != data:
            raise ValueError("Source or training input changed while running")
        if model:
            published = sealed_write(
                root / "model.json",
                {k: v for k, v in model.items() if k != "artifact_sha256"},
            )
            if published != model:
                raise ValueError("Model publication mismatch")
        elif (root / "model.json").exists():
            raise ValueError("Unexpected model for abstained task")
        rows = [
            row
            for branch in decision.get("branches", [])
            for row in (branch["parent"], *branch["trials"])
        ]
        work = {
            name: sum(r[name] for r in rows)
            for name in ("search_calls", "retry_calls", "sensitivity_calls")
        }
        if guarded:
            probes = [branch["probe_calls"] for branch in decision.get("branches", [])]
            cap = 2 * policy["max_probe_arms"] * policy["probe_calls_per_start"]
            if any(n < 0 or n > cap for n in probes):
                raise ValueError("Response probe budget exceeded")
            work["probe_calls"] = sum(probes)
            work["search_calls"] += sum(probes)
            decision["disposition"] = training_actions.decide(decision)
        return sealed_write(
            root / "decision.json",
            decision
            | {
                "plan": manifest["artifact_sha256"],
                "fits": len(rows),
                "work": work,
                "training_only": True,
                "specification_changed": False,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--task",
        required=True,
        help="Public release directory name or " + ", ".join(sorted(intake.TASKS)),
    )
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--calls", type=int, default=1500)
    parser.add_argument("--omit", action="append", default=[])
    parser.add_argument(
        "--guarded",
        action="store_true",
        help="Enable joint training with evidence, interval and response checks",
    )
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Use identified responses to guide graph search",
    )
    args = parser.parse_args()
    decision = run(
        args.root,
        args.task,
        limit=args.limit,
        calls=args.calls,
        omit=tuple(args.omit),
        joint=args.joint,
        guarded=args.guarded,
    )
    print(json.dumps({k: v for k, v in decision.items() if k != "branches"}, indent=2))


if __name__ == "__main__":
    main()
