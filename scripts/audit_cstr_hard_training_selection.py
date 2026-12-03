"""Replay model selection using only training events unseen by the proposer."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import fit_hard_public_proposals as original

ROOT = Path("output/cstr-hard-training-selection-cv")


def rotations(ids: list[str], exposed: list[str]) -> dict[str, list[list[str]]]:
    """Construct leave-one-out and reciprocal half-panels on eight eligible events."""
    if (
        len(ids) != 16
        or len(set(ids)) != 16
        or len(exposed) != 8
        or len(set(exposed)) != 8
        or not set(exposed) <= set(ids)
        or not all(i.startswith("train_") for i in ids)
    ):
        raise ValueError(
            "Expected 16 unique training events, including 8 proposal events"
        )
    unseen = sorted(set(ids) - set(exposed))
    return {
        "leave_one_event_out": [[i] for i in unseen],
        "two_halves": [unseen[::2], unseen[1::2]],
    }


def _assess(spec: dict, names: list, target: str, rows: dict, held: list) -> dict:
    """Fit from registered starts and score the excluded complete events."""
    fit_rows = {k: r for k, r in sorted(rows.items()) if k not in held}
    model = original.engine.ExplicitForecast(spec, names)
    fit = original.engine.fit(
        model,
        original._inputs(fit_rows, target),
        {k: v["targets"][target] for k, v in fit_rows.items()},
        max_nfev=original.MAX_NFEV,
    )
    if "parameters" not in fit:
        return {"fit": fit, "events": {}}
    scale = original._target_scale(fit_rows, sorted(fit_rows), target)
    predictions = original.predict(
        spec,
        names,
        fit["parameters"],
        original._inputs({k: rows[k] for k in held}, target),
        scale,
    )
    scores = original._score(predictions, rows, target, scale)["events"]
    return {"fit": fit, "events": scores, "scale": scale}


def _summary(scores: dict, held: set) -> dict:
    """Require a complete set of out-of-fold forecasts for a selectable model."""
    if set(scores) != held or any("nmse" not in s for s in scores.values()):
        return {"mean_nmse": None}
    return {
        "mean_nmse": float(np.mean([s["nmse"] for s in scores.values()])),
        "shape_passes": sum(s["joint_pass"] for s in scores.values()),
        "event_nmse": {i: s["nmse"] for i, s in scores.items()},
    }


def run(root: Path, source: Path, public: Path) -> dict:
    """Register splits and fitting policy, then checkpoint each model and fold."""
    with _lock(root):
        packet = original.provenance(source, public)
        generation = original.replies.worker.load_manifest(source)
        rows = original.discovery.load_rows(public, "train")
        target, units = original.discovery.metadata(public)
        names = sorted(set(units) - {target})
        models = {
            k: v | ({"target_domain": "positive"} if units[target] == "K" else {})
            for k, v in packet["models"].items()
            if not v.get("ambiguous", False)
        }
        folds = rotations(sorted(rows), generation["fit_events"])
        held = set(rows) - set(generation["fit_events"])
        plan = {
            "protocol": "training-selection-replay-1",
            "generated_requests": generation["sha256"],
            "models": models,
            "public_dataset": public.name,
            "training_files": {
                k: original._file_hash(public / k)
                for k in ["train.json", "proposer_prompt.txt", "specification.json"]
            },
            "training_events": sorted(rows),
            "exposed_to_proposer": generation["fit_events"],
            "folds": folds,
            "primary": "leave_one_event_out",
            "secondary": "two_halves",
            "rank": "mean event NMSE using fold fit-only variance, then seed label",
            "budget": {"max_nfev": original.MAX_NFEV, "starts": 3, "warm_start": False},
            "interpretation": "Retrospective design; validation and test excluded.",
            "sources": {
                p.name: original._file_hash(p)
                for p in (
                    Path(__file__),
                    Path(original.__file__),
                    Path(original.engine.__file__),
                    Path(original.discovery.__file__),
                )
            },
            "versions": {name: version(name) for name in ("numpy", "scipy", "casadi")},
        }
        plan_hash = content_hash(plan)
        sealed_write(root / "plan.json", plan)
        results = {}
        for method, panels in folds.items():
            model_summaries = {}
            for label, spec in sorted(models.items()):
                scores = {}
                for index, panel in enumerate(panels):

                    def assess(spec=spec, panel=panel):
                        return _assess(spec, names, target, rows, panel)

                    result = original.discovery.checkpoint(
                        root, f"{method}-{index}-{label}", plan_hash, assess
                    )
                    scores.update(result["events"])
                model_summaries[label] = _summary(scores, held)
            eligible = {
                k: v for k, v in model_summaries.items() if v["mean_nmse"] is not None
            }
            ranking = sorted(eligible, key=lambda k: (eligible[k]["mean_nmse"], k))
            results[method] = {"models": model_summaries, "ranking": ranking}
        sealed_write(root / "summary.json", {"upstream": plan_hash, "results": results})
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--public", type=Path, default=original.PUBLIC)
    parser.add_argument("--source", type=Path, default=original.SOURCE)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.source, args.public), indent=2))
