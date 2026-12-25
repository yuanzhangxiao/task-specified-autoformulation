"""Separate design, graph fitting, measurement and label stages for confirmation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.ordered_assessment import geometry, storage
from scripts.probabilistic_assessment import sequential, study
from scripts.probabilistic_assessment.posterior import Prior

from . import systems, transfer, verify

STAGES = ("design", "issue", "assess", "score")


def _key(root: Path, name: str, expected: str) -> dict:
    return storage.read(root / (name + ".json"), expected)


def _protocol(root: Path, draws) -> dict:
    """Commit questions, all split hashes, labels and decision code before fitting."""
    roster = {}
    for k, d in draws.items():
        p = d.public
        design = {**p, "a": {"x": p["a"]["x"]}}
        roster[k] = [
            content_hash(v) for v in (design, p["a"]["y"], d.outcomes, d.truth)
        ]
    files = [
        __file__,
        systems.__file__,
        transfer.__file__,
        sequential.__file__,
        study.__file__,
        verify.__file__,
    ]
    return {
        "count": len(roster),
        "protocol": storage.export(
            root / "protocol.json",
            {
                "hashes": roster,
                "prior": [1 / 3] * 3,
                "scale_sd": 1.0,
                "delta_sd": 0.5,
                "alpha": 0.025,
                "source": {Path(f).name: ids.sha(Path(f)) for f in files},
            },
        ),
    }


def _joint(root: Path, folder: Path, bank: str, results: str) -> dict:
    """Reuse sealed A and B terms. No new fit. No access to evaluator labels."""
    forecasts = _key(root, "bank", bank)["rows"]
    decisions = study.decisions(root, results)
    manifest = storage.read(folder / "manifest.json", ids.sha(folder / "manifest.json"))
    ids.exact(manifest, set(decisions))
    joined = {}
    for i, d in decisions.items():
        f = _key(root / "issued", i, forecasts[i])["value"]
        prior = Prior.read(d["prior"])
        p = _key(folder / "public", i, manifest[i])
        if (
            prior.masses != (1 / 3,) * 3
            or prior.scale != p["sd"]
            or prior.delta != 0.5 * p["sd"]
            or d["one_query_exclusion_level"] != 0.025
            or f["assumptions"] != d["prior"]
        ):
            raise ValueError("Settings differ from protocol")
        a = geometry.build(np.asarray(p["a"]["x"]), p["query"])
        q = d["probability"]
        result = sequential.update(
            prior,
            0.025,
            f["training_log_factors"],
            q.get("log_factors"),
            a.dimensions,
            d["dimensions"],
        )
        for key, p1 in q.get("with_training", {}).items():
            if (
                key in result["class_probabilities"]
                and p1 is not None
                and not np.isclose(
                    result["class_probabilities"][key], p1, rtol=1e-10, atol=1e-12
                )
            ):
                raise ArithmeticError("Different sequential likelihood")
        joined[i] = result
    return joined


def run(
    stage: str, folder: Path, previous: str | None = None, workers: int = 1
) -> dict:
    """Each release needs its predecessor's digest and reproduces all prior locks."""
    number = STAGES.index(stage)
    if bool(previous) != (number > 0):
        raise ValueError("Pass previous only after registration")
    root = folder / "assessment"
    data = folder / "data"
    with _lock(folder):
        if number:
            storage.read(folder / (STAGES[number - 1] + ".json"), previous)
        draws = {}
        for d in transfer.draws():
            if d.identifier in draws:
                raise ValueError("Repeated case")
            draws[d.identifier] = d
        info = _protocol(folder, draws)

        def commit(k):
            digest = storage.export(folder / (STAGES[k] + ".json"), info)
            if k + 1 == number and previous != digest:
                raise ValueError("Changed predecessor")
            return {"digest": digest, **info}

        registered = commit(0)
        if not number:
            return registered
        roster = {
            k: storage.export(data / "public" / (k + ".json"), d.public)
            for k, d in draws.items()
        }
        manifest = storage.export(data / "manifest.json", roster)
        info["manifest"] = manifest
        info["bank"] = study.run("issue", data, root, manifest, workers)["bank"]
        issued = commit(1)
        if number == 1:
            return issued
        bank = info["bank"]
        values = storage.export(
            data / "b.json", {k: d.outcomes for k, d in draws.items()}
        )
        info["responses"] = values
        results = study.run("assess", data, root, manifest, workers, bank, values)[
            "results"
        ]
        info["results"] = results
        joint = _joint(root, data, bank, results)
        info["joint"] = storage.export(folder / "joint.json", joint)
        tested = commit(2)
        if number == 2:
            return tested
        truth = {k: d.truth for k, d in draws.items()}
        info["labels"] = storage.export(data / "labels.json", truth)
        score = verify.run(
            folder / "scores",
            study.decisions(root, results),
            joint,
            truth,
            tested["digest"],
        )
        info.update(score)
        return commit(3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--previous")
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
