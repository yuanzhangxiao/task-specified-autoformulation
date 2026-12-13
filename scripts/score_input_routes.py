"""Score frozen alternatives, including the same-parent supplied-trace control."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.research.observed_intermediate import auxiliary_replay
from autoformalism.staged_topology import content_hash
from scripts import review_public_routes as review
from scripts import run_automatic_construction as base
from scripts import run_common_construction as run
from scripts import score_common_construction as previous
from scripts import score_input_revision


def _scored(packet, contract, train, val, spec, fit, *, check_profile=True):
    """Separate independent review, target errors and any measured intermediate."""
    audit = review.audit(packet, contract, spec, fit, train) if check_profile else None
    result = gates.replay(spec, fit, val, "val", contract)
    result["profile"] = audit
    change = spec.get("revision", {})
    if change.get("form") == "observed_intermediate":
        aux = change["observed"]
        # Demonstrate invariance to erasing this measured history after t0.
        blind = [
            r
            | {
                "auxiliaries": r["auxiliaries"]
                | {aux: [r["auxiliaries"][aux][0]] * len(r["time"])}
            }
            for r in val
        ]
        if (
            result["curves"]
            != gates.replay(spec, fit, blind, "val", contract)["curves"]
        ):
            raise ValueError("Forecast depends on the replaced auxiliary history")
        result["intermediate"] = auxiliary_replay(spec, fit, val, "val")
        result["history_erased_identical"] = True
        result["reasons"].extend(result["intermediate"]["reasons"])
    if result["curves"]:
        result["rmse"] = {
            name: float(
                np.sqrt(
                    np.mean(
                        [
                            np.mean(
                                (
                                    np.subtract(
                                        c["observed"][name], c["predicted"][name]
                                    )[1:]
                                )
                                ** 2
                            )
                            for c in result["curves"]
                        ]
                    )
                )
            )
            for name in contract["targets"]
        }
    return result


def score(root: Path) -> dict:
    """Seal all training choices including controls, then access validation."""
    with _lock(root):
        plan, records, decision, train = run.verified(root, suite=True)
        package = previous._package(root, plan, records, decision)
        policy = plan["settings"]
        cases, controls, models = {}, {}, {}
        for task, item in policy["inputs"].items():
            packet = base.PUBLIC / policy["releases"][task]
            contract = item["contract"]
            keys = [k for k, job in plan["jobs"].items() if job["task"] == task]
            kept = [k for k in keys if records[k]["choice"]]
            control = [k for k in keys if k in decision["conditional_parents"]]
            summary = cases[task] = {
                "fits": len(keys),
                "qualified": len(kept),
                "attempts": sum(len(records[k]["attempts"]) for k in keys),
                "winner": decision["leaders"][str(max(policy["limits"]))][task],
                "without_intermediate": decision["without_intermediate"][task],
            }
            if not kept and not control:
                continue
            val = base.events(packet, "val")
            summary["validation"] = content_hash(val)
            summary["validation_events"] = len(val)
            summary["varying_validation_events"] = {
                driver: sum(
                    min(r["inputs"][driver]) < max(r["inputs"][driver]) for r in val
                )
                for driver in contract["external_inputs"]
            }
            for k in control:
                controls[k] = _scored(
                    packet,
                    contract,
                    train[task],
                    val,
                    plan["jobs"][k]["spec"],
                    records[k]["fit"],
                    check_profile=False,
                )
            for k in kept:
                picked = run.selected(plan["jobs"][k], records[k])
                models[k] = _scored(
                    packet, contract, train[task], val, picked["spec"], picked["fit"]
                )
            summary["reviewed_and_replayed"] = sum(
                not models[k]["reasons"]
                and models[k]["profile"]["status"] == "verified"
                for k in kept
            )
        return sealed_write(
            root / "scores.json",
            {
                "frozen": decision["artifact_sha256"],
                "models": models,
                "training_models": package["artifact_sha256"],
                "controls": controls,
                "cases": cases,
                "abstentions": policy["abstentions"],
                "test_data_opened": False,
                "scoring_sources": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (
                        Path(__file__),
                        Path(review.__file__),
                        Path(previous.__file__),
                        Path(score_input_revision.__file__),
                    )
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.SUITE_ROOT)
    batch = score(parser.parse_args().root)
    for task, case in batch["cases"].items():
        best = batch["models"].get(case["winner"], {})
        print(
            task,
            case["fits"],
            case["qualified"],
            case.get("reviewed_and_replayed"),
            case["winner"],
            best.get("nmse"),
            best.get("reasons"),
        )
    print("Interpretation abstentions", len(batch["abstentions"]))
