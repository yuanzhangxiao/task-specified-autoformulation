"""Post-selection T2 evaluation against independent profiles and the earlier run."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks as checks
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as base
from scripts import run_input_revision as run
from scripts.score_automatic_construction import _meals


def _routes(contract: dict) -> dict:
    return {
        (p["source"], p["target"], p["kind"]): p["requirement_id"]
        for p in contract["required_paths"]
    }


def assess_profile(spec, fit, train, parsed, reviewed):
    """Match memory claims by endpoints, never by the variable name or fit score."""
    new, old = _routes(parsed), _routes(reviewed)
    alias = {new[path]: old[path] for path in new.keys() & old.keys()}
    candidate = deepcopy(spec)
    for binding in candidate["evidence"]["assignments"]:
        rid = binding["requirement_id"]
        if rid not in alias:
            return {"reasons": ["unmapped delayed route"]}
        binding["requirement_id"] = alias[rid]
    return checks.training_checks(reviewed, candidate, fit, train)


def max_difference(before: list, after: list) -> dict:
    """Compare every target on each common measurement grid."""
    if not before:
        raise ValueError("Expected forecasts")
    differences = {}
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in ("trajectory_id", "time", "observed")):
            raise ValueError("Different validation observations")
        differences[a["trajectory_id"]] = {
            n: float(np.max(abs(np.subtract(a["predicted"][n], b["predicted"][n]))))
            for n in a["observed"]
        }
    return differences


def refined(spec, fit, rows, split, curves):
    """Report disagreement with an independent, fourfold finer replay."""
    names = sorted(fit["scales"])
    model = solver._Rollout(spec["graph"], spec["formula"], names, 16)
    result = model.run(
        [model.record(r) for r in solver._rows(rows, split)],
        [fit["parameters"][p] for p in model.parameters],
    )
    return {
        n: max(
            float(np.max(abs(y[i] - c["predicted"][n])))
            for (y, _), c in zip(result, curves, strict=True)
        )
        for i, n in enumerate(names)
    }


def _summarize(spec, fit, rows, split, contract):
    result = checks.replay(spec, fit, rows, split, contract)
    if result["reasons"]:
        raise ValueError(f"Forecast replay failed on {split}: {result['reasons']}")
    curves = result["curves"]
    summary = _meals(rows, curves, fit["scales"], spec)
    meals = [r for r in summary["by_event"].values() if r["meal_count"]]
    return (
        result
        | summary
        | {
            "meal_event_nmse": float(np.mean([r["nmse"] for r in meals]))
            if meals
            else None,
            "refinement": refined(spec, fit, rows, split, curves),
        }
    )


def score(root: Path, packet: Path, archive: Path) -> dict:
    """Use the sealed choice or abstain. No feedback goes back to the search."""
    with _lock(root):
        plan, parents, edits, frozen, train = run.verified(packet, root)
        chosen = frozen["selection"]
        header = {
            "frozen": frozen["artifact_sha256"],
            "chosen": chosen,
            "test_data_opened": False,
        }
        if not chosen:
            return sealed_write(root / "scores.json", header | {"status": "abstained"})
        parsed = plan["settings"]["inputs"]["system"]["contract"]
        reviewed = base._contract(packet, (packet / "proposer_prompt.txt").read_text())
        candidates = {
            k: parents[k] | {"spec": plan["candidates"][k]["spec"]}
            for k in frozen["findings"]
        } | edits
        checks_by_model = {
            k: assess_profile(r["spec"], r["fit"], train, parsed, reviewed)
            for k, r in candidates.items()
            if not r["audit"]["reasons"]
        }
        parent = chosen.rsplit("-", 1)[0] if chosen in edits else chosen
        old = sealed_read(archive / "scores.json")
        (previous,) = [r for r in old["rows"] if r["chosen"] and r["task"] == "t2-easy"]
        val = base.events(packet, "val")
        if content_hash(val) != old["validation"]["t2-easy"]:
            raise ValueError("Historical validation split differs")
        results = {}
        for key in dict.fromkeys([parent, chosen]):
            model = candidates[key]
            spec, fit = model["spec"], model["fit"]
            results[key] = {
                "spec": spec,
                "parameters": fit["parameters"],
                "train": _summarize(spec, fit, train, "train", reviewed),
                "val": _summarize(spec, fit, val, "val", reviewed),
            }
        before, after = results[parent], results[chosen]
        return sealed_write(
            root / "scores.json",
            header
            | {
                "status": "scored",
                "parent": parent,
                "results": results,
                "profile_results": checks_by_model,
                "profile": reviewed,
                "same_endpoints": _routes(parsed).keys() == _routes(reviewed).keys(),
                "validation": content_hash(val),
                "reference": previous["id"],
                "reference_scores": old["artifact_sha256"],
                "reference_nmse": previous["validation_nmse"],
                "reference_difference": max_difference(
                    previous["curves"], after["val"]["curves"]
                ),
                "train_difference": max_difference(
                    before["train"]["curves"], after["train"]["curves"]
                ),
                "val_difference": max_difference(
                    before["val"]["curves"], after["val"]["curves"]
                ),
                "active_events": {
                    s: {
                        k: [r["trajectory_id"] for r in rows if any(r["inputs"][k])]
                        for k in parsed["external_inputs"]
                    }
                    for s, rows in (("train", train), ("val", val))
                },
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=run.ROOT)
    p.add_argument("--packet", type=Path, default=run.PACKET)
    p.add_argument("--archive", type=Path, default=base.ROOT)
    opts = p.parse_args()
    summary = score(opts.root, opts.packet, opts.archive)
    print(summary["status"], summary["chosen"], summary["artifact_sha256"])
