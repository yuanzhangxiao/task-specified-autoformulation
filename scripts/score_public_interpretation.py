"""Score only locked training decisions. Never supply these rubrics to generation."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.staged_topology import content_hash
from scripts import public_interpretation as pilot
from scripts import review_interpreted_routes as review
from scripts import run_common_construction as run
from scripts import score_common_construction as prior


def _score(packet, contract, candidate, train, val):
    fit, spec = candidate["fit"], candidate["spec"]
    if fit["status"] != "fitted":
        return {"nmse": None, "reasons": [fit["status"]], "curves": []}
    audit = review.audit(packet, contract, spec, fit, train)
    scores = gates.replay(spec, fit, val, "val", contract)
    return scores | {
        "profile": audit,
        "train": candidate["audit"]["nmse"],
        "equations": spec["formula"]["equations"],
        "initializers": spec["formula"]["initializers"],
        "parameters": fit["parameters"],
        "training_reasons": candidate["audit"]["reasons"],
    }


def _failures(record):
    """Count exactly one first barrier per unqualified parent."""
    if record["choice"]:
        return None
    if record["initial"]["reasons"]:
        return record["initial"]["reasons"][0]
    return record["audit"]["reasons"][0]


def _trial_scores(packet, contract, train, val, choices, arms):
    keys = {"original", "refit", choices["grid"], choices["single"]}
    for field in ("nominated", "lowest_train", "best_admissible"):
        if choices[field]:
            keys.add(choices[field])
    return {k: _score(packet, contract, arms[k], train, val) for k in sorted(keys)}


def score(root: Path = pilot.ROOT):
    """Separate answer accuracy, downstream coverage, fits and validation."""
    with _lock(root / "new"):
        locked, plan, results, frozen, rows, replies, groups = pilot._freeze(root, 0)
        old_plan, old_results, controls, old_rows = run.verified(
            root / "controls", suite=True
        )
        index = sealed_read(root / "index.json")
        old_scores = sealed_read(pilot.REFERENCE / "scores.json")
        if (
            old_scores["frozen"]
            != sealed_read(pilot.REFERENCE / "frozen.json")["artifact_sha256"]
        ):
            raise ValueError("Baseline scores differ")
        old_models = prior._package(root / "controls", old_plan, old_results, controls)
        new_models = prior._package(root / "new", plan, results, frozen)
        archive = sealed_write(
            root / "training_models.json",
            {
                "frozen": locked["artifact_sha256"],
                "protocol": "public-interpretation-training-1",
                "models": old_models["models"] | new_models["models"],
                "leaders": locked["leaders"],
            },
        )
        grid = sealed_read(root / "grid" / "plan.json")
        tasks = {}
        for t, release in plan["settings"]["releases"].items():
            packet = run.base.PUBLIC / release
            meta = index["tasks"][t]
            label = meta["interpretation"]
            raw = replies.get(label, {})
            review_reply = review.audit_reply(packet, raw)
            case = tasks[t] = {
                "label": label,
                "reply": raw,
                "audit": review_reply,
                "protected": t in old_rows,
                "leader": locked["leaders"].get(t),
                "verified": False,
            }
            if t in plan["settings"]["abstentions"]:
                case.update(plan["settings"]["abstentions"][t])
                continue
            if case["protected"]:
                jobs, fits, train = old_plan, old_results, old_rows[t]
            else:
                jobs, fits, train = plan, results, rows[t]
            contract = jobs["settings"]["inputs"][t]["contract"]
            eligible = [k for k, j in jobs["jobs"].items() if j["task"] == t]
            failures = Counter(_failures(fits[k]) for k in eligible)
            case.update(
                fits=len(eligible),
                qualified=failures.pop(None, 0),
                failures=dict(failures),
                stage="training",
            )
            if not case["leader"]:
                continue
            k = case["leader"]
            choice = run.selected(jobs["jobs"][k], fits[k])
            val = run.base.events(packet, "val")
            report = _score(packet, contract, choice, train, val)
            case.update(stage="selected", result=report, validation=content_hash(val))
            case["verified"] = (
                report["profile"]["status"] == "verified"
                and not report["reasons"]
                and report["nmse"] is not None
            )
            if case["protected"]:
                original = old_scores["models"][k]
                if (
                    report["curves"] != original["curves"]
                    or report["nmse"] != original["nmse"]
                ):
                    raise ValueError("Protected validation changed")
            if "expansion" in meta:
                name = meta["expansion"]
                decision = locked["family"]["choices"][t]
                arms = groups[name]
                expanded = _trial_scores(packet, contract, train, val, decision, arms)
                if expanded["original"]["curves"] != report["curves"]:
                    raise ValueError("Expansion control changed")
                case["experiment"] = {
                    "request": name,
                    "reply": replies.get(name, {}),
                    "menu": grid["tasks"][t]["candidates"],
                    "decision": decision,
                    "scores": expanded,
                    "diagnostics": {
                        k: {
                            "train": arm["audit"]["nmse"],
                            "reasons": arm["audit"]["reasons"],
                        }
                        for k, arm in arms.items()
                    },
                }
        return sealed_write(
            root / "scores.json",
            {
                "frozen": locked["artifact_sha256"],
                "archive": archive["artifact_sha256"],
                "scorers": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [
                        Path(__file__),
                        Path(review.__file__),
                        Path(prior.__file__),
                    ]
                },
                "provider": pilot.transport.audit(root),
                "tasks": tasks,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    for name, item in score(cli.parse_args().root)["tasks"].items():
        print(
            name,
            item["audit"]["status"],
            item["stage"],
            item["verified"],
            item.get("result", {}).get("nmse"),
        )
