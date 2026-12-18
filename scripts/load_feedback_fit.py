"""Read one locked training decision for post-fit diagnosis, without running a search.

Only a protected recovery has all three reference fits. Ordinary selections and
abstentions are reported in the coverage ledger and never silently refitted.
"""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import continue_guarded_response as release
from scripts import protected_response as protected
from scripts import run_response_rehearsal as study


def _index(root: Path) -> tuple[dict, dict]:
    """Check the archived protocol and partition without reloading any events."""
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "locked.json")
    policy = study.POLICY | {
        "protocol": "joint-protected-response-1",
        "protected": True,
        "recovery": protected.POLICY,
    }
    construction = study.base.POLICY | {
        "protocol": "guarded-joint-rehearsal-1",
        "guarded": True,
    }
    if (
        lock["plan"] != plan["artifact_sha256"]
        or plan["policy"] != policy
        or plan["construction"]["policy"] != construction
    ):
        raise ValueError("Expected a locked protected rehearsal")
    expected = set()
    for name, case in plan["construction"]["cases"].items():
        splits = study.base.splits(case["data"]["events"])
        if not name.replace("-", "_").isidentifier() or case["splits"] != splits:
            raise ValueError("Unexpected training partition")
        expected.update(f"{name}/{fold}" for fold in case["splits"])
    if not expected or expected != lock["choices"].keys():
        raise ValueError("Incomplete training lock")
    return plan, lock


def labels(root: Path) -> list[str]:
    """Return the complete label inventory, including abstentions."""
    return sorted(_index(root)[1]["choices"])


def _source(
    root: Path, joint: Path | None, label: str, plan: dict, choice: dict, coverage: dict
) -> tuple[Path, dict, str]:
    """Bind the selection to its own joint fit and restricted trials."""
    out = root / label
    folder = out / "joint"
    if plan["reuse"] is not None:
        joint = joint or root.parent / "joint"
        completed = sealed_read(joint / "completed.json")
        if (
            completed["artifact_sha256"] != plan["reuse"]
            or completed["plan"] != content_hash(plan["construction"])
            or completed["decisions"][label] != choice["joint"]
        ):
            raise ValueError("Mismatched parent rehearsal")
        folder = joint / label
    decision, _ = study.original._verify_fold(
        folder,
        choice["joint"],
        plan["construction"]["implementation"],
        coverage["input"],
        choice["omitted"],
        guarded=True,
    )
    study.audit_training_actions._check_receipts(folder, decision)
    pin = content_hash([choice["joint"], coverage])
    selected = sealed_read(out / "selection.json")
    result = {
        k: v
        for k, v in choice.items()
        if k not in {"artifact_sha256", "plan", "coverage", "omitted", "joint"}
    }
    if (
        selected["upstream"] != pin
        or selected["result"] != result
        or decision.get("input_opportunities", coverage["screen"]) != coverage["screen"]
    ):
        raise ValueError("Mismatched training selection")
    if "trials" in choice:
        parents = {b["parent"]["id"]: b["parent"] for b in decision["branches"]}
        if parents.keys() != choice["trials"].keys():
            raise ValueError("Incomplete response comparison")
        for name, entry in parents.items():
            trial = sealed_read(out / "trials" / f"{name}.json")
            if (
                trial["upstream"] != content_hash([pin, entry, coverage["screen"]])
                or trial["result"] != choice["trials"][name]
            ):
                raise ValueError("Mismatched restricted trial")
    return folder, decision, content_hash([pin, choice.get("trials", {})])


def _terminal(
    path: Path, pin: str, engine, prior: tuple, seed: int, stages: list
) -> dict:
    """Read both independent starts, including the exact warm-start lineage."""
    policy = protected.POLICY
    budgets = [policy["calls_per_start"], policy["retry_calls_per_start"]]
    if not 1 <= len(stages) <= len(budgets):
        raise ValueError("Invalid number of recovery stages")
    warm = [None, None]
    for k, stage in enumerate(stages):
        steps = policy["grid"] * policy["retry_factor"] ** k
        budget = budgets[k]
        attempts = []
        for i, params in enumerate(warm):
            start = params or dict(
                zip(engine.keys, engine.starts[i].tolist(), strict=True)
            )
            # Match continue_start's checkpoint key without invoking its
            # compute-on-miss fallback. Absent evidence must stay absent.
            key = content_hash(
                [
                    pin,
                    engine.contract,
                    engine.train,
                    engine.spec,
                    prior,
                    policy["grid"],
                    seed,
                    start,
                    steps,
                    budget,
                    i,
                    policy["protection"],
                ]
            )
            record = sealed_read(path / f"grid{steps}-start{i}.json")
            if record["upstream"] != key or record["result"]["steps"] != steps:
                raise ValueError("Mismatched continuation lineage")
            attempts.append(
                record["result"]
                | {"initial": start, "start": i, "free": int(engine.free.sum())}
            )
        receipt = sealed_read(path / f"stage-{k}.json")
        if (
            receipt["artifact_sha256"] != content_hash({"pin": pin, **stage})
            or stage != protected._summary(attempts, budget, steps)
            or stage["agreement"] != (k == len(stages) - 1)
        ):
            raise ValueError("Missing independent terminal agreement")
        warm = [
            a["shot"]["parameters"] if not a["violations"] else None for a in attempts
        ]
        if warm[0] == warm[1]:
            warm = [None, None]
    return min(attempts, key=lambda a: (a["training_nmse"], a["start"]))


def _replay(
    path: Path,
    pin: str,
    model: dict,
    audit: dict,
    train: list,
    parent: tuple,
    seed: int,
    pair: dict,
) -> dict:
    """Verify the chosen checkpoint and recompute all three reports on its grid."""
    c, s, fit = model["contract"], model["spec"], model["fit"]
    first = protected.POLICY["grid"]
    e = protected._engine(c, s, train, seed, first)
    best = _terminal(path, pin, e, parent, seed, audit["stages"])
    if best["report"]["fit"] != fit or best["training_nmse"] != audit["row"]["nmse"]:
        raise ValueError("Selected fit differs from the agreed terminal")
    steps = best["steps"]
    e.set_resolution(steps)
    original = release._baseline(parent, c, train, steps)
    restricted = release._check(e, s["formula"]["parameters"])
    replay = e.replay({"parameters": fit["parameters"]})
    if not restricted or not replay:
        raise ValueError("Reference or terminal replay failed")
    curves = replay[1]["curves"]
    report = release.fit._describe(e, *replay)
    report["response_shape"] = release.response_shape.assess(report, curves)
    if (
        content_hash(report) != content_hash(best["report"])
        or protected._effects(e, restricted, report) != audit["effects"]
        or study.response_trials._trace(curves, pair) != audit["trace"]
        or release._losses(restricted, report)
        or release.guards.losses(e, restricted, report)
        or release.fit_protection.violations(original, report)
    ):
        raise ValueError("Protected training replay differs from receipt")
    return {
        "contract": c,
        "spec": s,
        "fit": fit,
        "train": train,
        "curves": curves,
        "report": report,
        "restricted": restricted,
        "original": original,
        "parent": parent,
        "seed": seed,
        "first_grid": first,
    }


def _references(
    folder: Path, decision: dict, pin: str, choice: dict, train: list
) -> tuple:
    """Tie the nominated restricted arm and its original parent to the recovery."""
    model = choice["model"]
    audit = choice["confirmation"]
    winner = study._nominate(choice["trials"])
    if not winner:
        raise ValueError("Missing restricted winner")
    _, name, arm, start = winner
    s = arm["spec"]
    warmed = s | {"formula": s["formula"] | {"parameters": start["shot"]["parameters"]}}
    roster = sealed_read(folder / "roster.json")
    if (
        name != audit["parent"]
        or arm["name"] != audit["form"]
        or warmed != audit["spec"]
        or model["spec"] != warmed
        or model["pin"] != pin
        or roster["upstream"] != decision["intake"]
    ):
        raise ValueError("Mismatched protected nomination")
    for branch, spec in zip(
        decision["branches"], roster["result"]["candidates"], strict=True
    ):
        entry = branch["parent"]
        if entry["id"] == name:
            parent = study._parent(folder, entry, spec)
            if parent["input_sha256"] != content_hash(
                [{"required_inputs": [], **model["contract"]}, spec, train]
            ):
                raise ValueError("Original parent used a different complement")
            return (spec, parent["fit"]), parent["seed"], choice["trials"][name]["pair"]
    raise ValueError("Missing original parent")


def _withheld(row: dict, choice: dict) -> dict:
    """Keep the reasons for abstention without surfacing a failed arm as a fit."""
    audit = choice.get("confirmation")
    if audit:
        row.update(action=audit["action"], diagnosis=audit["reasons"])
        if audit["stages"] and not audit["stages"][-1]["agreement"]:
            row.update(
                status="numerically_unresolved",
                reason="unresolved protected continuation",
                numerical_agreement=False,
            )
    else:
        reasons = set()
        for trial in choice.get("trials", {}).values():
            if trial.get("skip"):
                reasons.add(trial["skip"])
            for arm in trial.get("arms", []):
                for start in arm["starts"]:
                    reasons.update(start["reasons"])
        row["diagnosis"] = sorted(reasons)
    return row


def load(root: Path, label: str, *, joint: Path | None = None) -> dict:
    """Return training-only evidence or an explicit reason to withhold a probe."""
    plan, lock = _index(root)
    if label not in lock["choices"]:
        raise ValueError("Unknown rehearsal label")
    name, fold = label.split("/")
    case = plan["construction"]["cases"][name]
    omitted = case["splits"][fold]
    folder = root / label
    choice = sealed_read(folder / "choice.json")
    coverage = sealed_read(folder / "coverage.json")
    data = coverage["input"]
    events = sorted(set(case["data"]["events"]) - set(omitted))
    model = choice["model"]
    if (
        lock["choices"][label] != choice["artifact_sha256"]
        or choice["plan"] != lock["plan"]
        or coverage["plan"] != lock["plan"]
        or choice["coverage"] != coverage["artifact_sha256"]
        or data["release"] != case["data"]["release"]
        or data["prompt_sha256"] != case["data"]["prompt_sha256"]
        or data["events"] != events
        or data["omitted"] != omitted
        or choice["omitted"] != omitted
        or (model is None) != (choice["route"] == "abstain")
    ):
        raise ValueError("Unbound choice or training complement")
    row = {
        "label": label,
        "choice_sha256": choice["artifact_sha256"],
        "route": choice["route"],
        "action": None,
        "events": events,
        "omitted": omitted,
        "numerical_agreement": None,
        "status": "abstain",
        "reason": choice.get("reason"),
    }
    if choice["joint"] is None:
        if (
            model
            or row["reason"] != "missing schedule evidence"
            or not coverage["screen"]["blockers"]
        ):
            raise ValueError("Unverified missing comparison")
        return row | {
            "action": "insufficient_excitation",
            "blockers": coverage["screen"]["blockers"],
        }
    source, decision, pin = _source(root, joint, label, plan, choice, coverage)
    if not model:
        return _withheld(row, choice)
    if (
        not model["guarded"]
        or model["status"] != "selected"
        or model["artifact_sha256"]
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Invalid training export")
    if not choice.get("recovered"):
        entries = [
            r
            for b in decision["branches"]
            for r in (b["parent"], *b["trials"])
            if r["id"] == model["id"]
        ]
        if (
            len(entries) != 1
            or study._parent(source, entries[0], model["spec"])["fit"] != model["fit"]
        ):
            raise ValueError("Unbound ordinary fit")
        entry = entries[0]
        return row | {
            "status": "unsupported",
            "reason": "no protected reference pair",
            "action": entry["action"],
            "diagnosis": entry["reasons"],
            "numerical_agreement": entry["numerical_agreement"],
        }
    audit = choice["confirmation"]
    if (
        audit["status"] != "protected_agreement"
        or audit["reasons"]
        or not audit["row"]["numerical_agreement"]
        or audit["action"] != audit["row"]["action"]
        or audit["domain"]
    ):
        raise ValueError("Unconfirmed protected choice")
    text, train, actual = study.engine._input(name, omitted)
    contract = study.engine.prose_reader.incumbent(text, train)[1]
    if (
        data != actual
        or contract != model["contract"]
        or study.audit_joint_coverage.opportunities(contract, train)
        != coverage["screen"]
    ):
        raise ValueError("Changed training evidence")
    refs = _references(source, decision, pin, choice, train)
    row.update(
        status="ready",
        numerical_agreement=True,
        action=audit["action"],
        diagnosis=audit["row"]["reasons"],
    )
    return row | _replay(folder / "protected", pin, model, audit, train, *refs)
