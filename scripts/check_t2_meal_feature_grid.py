"""Reintegrate both fold-guided meal comparison arms without refitting."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_feature_revision as study


def refine(model: dict, name: str) -> tuple[dict, int]:
    """Change only the solver resolution in a copy of the frozen endpoint."""
    copied = deepcopy(model)
    if name == "baseline":
        source = copied
    elif copied.get("protocol") == study.model.PROTOCOL and name == ".".join(
        copied.get(k, "") for k in ("mode", "anchor", "penalty")
    ):
        source = copied["baseline"]
    else:
        raise ValueError("Unknown frozen meal family")
    parent = source["reference"]["parent"]
    steps = parent["substeps"]
    if type(steps) is not int or steps < 1:
        raise ValueError("Invalid solver resolution")
    parent["substeps"] = steps * 4
    return copied, steps


def check(root: Path) -> dict:
    """Verify the original curves and rerun with fourfold finer integration."""
    plan, lock, scores = (
        sealed_read(root / n) for n in ("plan.json", "choices.json", "summary.json")
    )
    archive = study.earlier.DEFAULT
    archived = sealed_read(archive / "endpoints.json")
    rows = study.prior.base.load_rows()
    if (
        scores["choices"] != lock["artifact_sha256"]
        or lock["plan"] != plan["artifact_sha256"]
        or scores["plan"] != plan["artifact_sha256"]
        or content_sha256(rows) != plan["training"]
        or archived["artifact_sha256"] != plan["family12_endpoints"]
        or archived["plan"] != plan["old_plan"]
        or set(rows) != set(scores["curves"])
    ):
        raise ValueError("Grid replay inputs changed")
    cases = {}
    events = {name: {} for name in ("baseline", "revised")}
    for key, panel in plan["panels"].items():
        choice = sealed_read(root / "decisions" / (key + ".json"))
        fitted = sealed_read(root / "models" / (key + ".json"))
        comparator = sealed_read(archive / "fits" / key / "family12.json")
        if (
            choice["artifact_sha256"] != lock["decisions"][key]
            or fitted["artifact_sha256"] != lock["endpoints"][key]
            or fitted["inputs"]["decision"] != choice["artifact_sha256"]
            or comparator["artifact_sha256"]
            != archived["folds"][key]["endpoints"]["family12"]
        ):
            raise ValueError("Frozen comparison endpoints differ")
        d = choice["value"]
        ids = study.earlier.refit_ids(panel)
        var = d["variances"]
        for arm, name, model in (
            ("baseline", "baseline", comparator["value"]),
            ("revised", d["selected"], fitted["value"]),
        ):
            if sorted(model["fit_ids"]) != ids:
                raise ValueError("Grid endpoint was fitted on a different cohort")
            finer, steps = refine(model, name)
            for i in panel["assessment_ids"]:
                if i in ids or i in events[arm] or not i.startswith("train_"):
                    raise ValueError("Grid replay would reuse an assessment event")
                row = rows[i]
                saved = sealed_read(root / "curves" / (i + ".json"))
                if (
                    saved["artifact_sha256"] != scores["curves"][i]
                    or saved["choices"] != lock["artifact_sha256"]
                    or saved["fold"] != key
                    or saved["variances"] != var
                ):
                    raise ValueError("Original curve differs")
                p, q = (study.predict(name, ep, row) for ep in (model, finer))
                for k in var:
                    np.testing.assert_allclose(
                        p[k], saved["predictions"][arm][k], rtol=1e-11, atol=1e-9
                    )
                original = study.trial.measure(row, p, var)
                refined = study.trial.measure(row, q, var)
                if study.missing(original) != study.missing(scores["events"][arm][i]):
                    raise ValueError("Original feature scores differ")
                events[arm][i] = refined
                cases.setdefault(i, {})[arm] = {
                    "substeps": [steps, steps * 4],
                    "old_failures": study.missing(original),
                    "new_failures": study.missing(refined),
                    "peak_times": (refined.get("prominent_peaks") or {}).get(
                        "forecast"
                    ),
                    "max_difference": {
                        k: float(np.max(np.abs(p[k] - q[k]))) for k in var
                    },
                }
    if any(set(ledger) != set(rows) for ledger in events.values()):
        raise ValueError("Incomplete refinement")
    metrics = {
        arm: study.grouping.aggregate_groups(rows, ledger)
        for arm, ledger in events.items()
    }
    return sealed_write(
        root / "grid-check.json",
        {
            "source": scores["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "code": study.prior.seq.metrics.prior._hash(Path(__file__)),
            "cases": cases,
            "metrics": metrics,
            "changed": {
                arm: [
                    i
                    for i, c in cases.items()
                    if c[arm]["old_failures"] != c[arm]["new_failures"]
                ]
                for arm in events
            },
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=study.DEFAULT)
    result = check(parser.parse_args().source)
    print(result["changed"])
    print(
        {
            n: (s["meal_only"]["complete_with_peaks"], s["meal_only"]["nmse"])
            for n, s in result["metrics"].items()
        }
    )
