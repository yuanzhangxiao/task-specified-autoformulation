"""Export the all-training basal coefficients with a unanimously selected gain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import select_t2_undershoot_gain as search
from scripts import t2_insulin_undershoot_fits as engine

POLICY = "observed_nadir_mae"


def selected_gain(
    dest: Path, source: dict, grid_plan: dict, locked: dict
) -> tuple[float, dict]:
    """Check the four gain choices against their frozen selection receipts."""
    episodes = {ep["episode"]: ep for ep in source["episodes"]}
    grid = grid_plan["gain_grid"]
    if (
        grid_plan["source_choices_sha256"] != source["artifact_sha256"]
        or grid != list(search.GAINS)
        or POLICY not in grid_plan["policies"]
        or grid_plan["required_selection_events"] != 4
        or locked["plan_sha256"] != grid_plan["artifact_sha256"]
        or len(episodes) != 4
        or set(episodes) != set(locked["episodes"])
    ):
        raise ValueError("The gain selection plan or episodes differ from the search")
    selected = {}
    for name, ep in episodes.items():
        rec = locked["episodes"][name]
        ids = ep["selection_ids"]
        if (
            len(ids) != len(set(ids))
            or len(ids) != 4
            or set(ids).intersection(ep["fit_ids"])
            or set(ids).intersection(ep["assessment_ids"])
            or rec["selection_ids"] != ids
            or rec["basal_start"] != ep["arms"]["parent"]["fit"]
        ):
            raise ValueError(
                "Selections differ from registered fitting and event roles"
            )
        candidates = []
        for k in grid:
            c = sealed_read(dest / "selection" / name / f"gain-{k:g}.json")
            if (
                c["inputs"]
                != {
                    "binding_sha256": grid_plan["artifact_sha256"],
                    "episode": name,
                    "ids": ids,
                    "gain": k,
                }
                or c["gain"] != k
            ):
                raise ValueError("Gain score belongs to another selection panel")
            candidates.append(c)
        if rec["scores"] != [c["artifact_sha256"] for c in candidates]:
            raise ValueError("Selection score receipts differ from the locked choices")
        selected[name] = search.gain_choice(candidates, POLICY)
        if rec["gain"][POLICY] != selected[name]:
            raise ValueError("Stored gain disagrees with the selection metric")
    gains = set(selected.values())
    if len(gains) != 1 or None in gains or 0.0 in gains:
        raise ValueError("Require a unanimous positive gain across the four panels")
    return gains.pop(), selected


def build_endpoint(parent: dict, records: list[dict], gain: float) -> dict:
    """Retain only the parent's actual fitted coefficients and prediction inputs."""
    ids = [r["trajectory_id"] for r in records]
    insulin, glucose = engine.fasting_references(records)
    if (
        parent["fit_ids"] != ids
        or parent["family"] != "basal"
        or not parent["qualified"]
        or parent["basal_calibration"] != insulin
        or parent["basal_level"] != insulin["basal_level"]
        or gain not in search.GAINS
        or gain <= 0
    ):
        raise ValueError("Fitting cohort, fasting calibration or selected gain differs")
    return {
        **{
            k: parent[k]
            for k in (
                "normalizers",
                "scales",
                "substeps",
                "fit_ids",
                "basal_level",
                "basal_calibration",
            )
        },
        "family": "glucose_suppression",
        "parameters": parent["parameters"] | {"suppression_gain": gain},
        "fasting_glucose": glucose["fasting_glucose"],
        "glucose_calibration": glucose,
    }


def export(root: Path) -> dict:
    """Freeze an endpoint after training-only replay of every event and target."""
    dest = root / "fixed-gain"
    train = engine.load_rows()
    plan = sealed_read(root / "plan.json")
    choices = sealed_read(root / "choices.json")
    manifest = sealed_read(root / "deployment/manifest.json")
    parent_model = sealed_read(root / "deployment/parent/model.json")
    panel = sealed_read(root / "panels/ALL.json")
    key = parent_model["fit"]
    if key not in panel["requests"]["parent"]:
        raise ValueError("Unknown parent start")
    fit = sealed_read(root / "fits/ALL" / f"{key}.json")
    grid = sealed_read(dest / "plan.json")
    lock = sealed_read(dest / "choices.json")
    ids = [f"train_{i:03d}" for i in range(16)]
    if (
        plan["training_sha256"] != content_sha256(train)
        or sorted(train) != ids
        or manifest["choices_sha256"] != choices["artifact_sha256"]
        or any(
            d["plan_sha256"] != plan["artifact_sha256"]
            for d in (choices, manifest, parent_model, panel)
        )
        or manifest["models"]["parent"] != parent_model["artifact_sha256"]
        or manifest["fit_ids"] != ids
        or panel["fit_ids"] != ids
        or parent_model["panel_sha256"] != panel["artifact_sha256"]
        or parent_model["fit_sha256"] != fit["artifact_sha256"]
        or panel["fit_digests"][key] != fit["artifact_sha256"]
        or parent_model["endpoint"] != fit["endpoint"]
    ):
        raise ValueError(
            "Mismatched full-training parent, deployment or fitting receipts"
        )
    for settings in (plan, grid):
        for name, expected in settings["code"].items():
            if (
                search.trial.basal.prior._hash(Path(__file__).with_name(name))
                != expected
            ):
                raise ValueError("Registered code differs from the fixed-gain search")
    gain, per_panel = selected_gain(dest, choices, grid, lock)
    recs = [train[k] for k in ids]
    parent = fit["endpoint"]
    endpoint = build_endpoint(parent, recs, gain)
    inputs = {
        "training_plan": plan["artifact_sha256"],
        "parent_model": parent_model["artifact_sha256"],
        "manifest": manifest["artifact_sha256"],
        "gain_plan": grid["artifact_sha256"],
        "gain_choices": lock["artifact_sha256"],
        "export_code": search.trial.basal.prior._hash(Path(__file__)),
    }
    path = dest / "model.json"
    if path.exists():
        saved = sealed_read(path)
        if saved["inputs"] != inputs:
            raise ValueError("Existing export belongs to a different plan or parent")
        return saved
    assessment, curves = search.trial.basal._score(
        endpoint, recs, panel["scales"], engine, curves=True
    )
    if set(assessment["events"]) != set(ids) or assessment["failures"]:
        raise ValueError(
            "Endpoint failed finite nonnegative replay on all training events"
        )
    for k, c in curves.items():
        assessment["events"][k]["undershoot"] = search.metrics.undershoot(
            c["time"], c["observed"]["I"], c["predicted"]["I"], endpoint["basal_level"]
        )
    training = search.summarize(assessment["events"])
    endpoint.update(
        qualified=True, training_nmse=training["nmse"], status="fixed_gain_evaluated"
    )
    return sealed_write(
        path,
        {
            "protocol": "t2-unanimous-nadir-gain-export-1",
            "inputs": inputs,
            "constructor": "scripts/t2_insulin_undershoot_fits.py",
            "constructor_sha256": plan["code"][Path(engine.__file__).name],
            "endpoint": endpoint,
            "equations": engine.equations(endpoint["family"]),
            "training_metrics": training,
            "training_events": assessment["events"],
            "qualification": (
                "All 16 training forecasts finite; "
                "all targets >= -1e-8 on the observation grid"
            ),
            "gain_selection": {
                "metric": POLICY,
                "grid": grid["gain_grid"],
                "choices": per_panel,
                "rule": "Export only for a unanimous positive training-panel choice",
            },
            "optimizer": {
                "new_optimizer_calls": 0,
                "parent_fit": key,
                "parent_fit_sha256": fit["artifact_sha256"],
                "parent_fit_status": parent["status"],
                "parent_residual_evaluations": parent["nfev"],
                "coefficient_treatment": (
                    "Frozen parent coefficients; gain selected across four panels"
                ),
            },
            "validation_status": "pending",
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=search.trial.DEFAULT)
    root = parser.parse_args().root
    with _lock(root / "fixed-gain"):
        rec = export(root)
    print(
        json.dumps(
            {
                "model": str(root / "fixed-gain/model.json"),
                "sha256": rec["artifact_sha256"],
                "training_nmse": rec["training_metrics"]["nmse"],
            }
        )
    )


if __name__ == "__main__":
    main()
