"""Post-freeze controls using previous validation forecasts, never construction."""

from __future__ import annotations

import argparse
from itertools import combinations
from math import isclose
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.discovery_checks import error
from autoformalism.staged_topology import content_hash
from scripts import revision_round_basin as storage
from scripts import run_automatic_construction as run
from scripts.score_automatic_construction import _meals


def archived(task: str, archive: Path, validation: list[dict]) -> list[dict]:
    """Load authenticated baselines independently of any new fitted forecast."""
    if task == "basin":
        study = archive / "revision-round-20261124"
        options = sealed_read(study / "frozen.json")["choices"]["basin"][
            "20b_all_nine"
        ]["20b"]
        (key,) = set(options.values())
        fit = sealed_read(study / "training.json")["cases"]["basin"]["fits"][key]["fit"]
        graph = sealed_read(
            archive / "basin-family-autopilot-20261123/verified/plan.json"
        )["graph"]
        formula = solver.validate_formula(
            graph, storage._formula({"up": 1.5, "down": 1.5})
        )
        forecast = solver.score_formula(graph, formula, fit, validation)
        if forecast["status"] != "scored":
            raise ValueError("Historical transfer forecast did not replay")
        return forecast["curves"]
    if task == "cstr-easy":
        records = sealed_read(archive / "cstr-shape-revision-v1/summary.json")[
            "validation"
        ]
        variant = "stock_balance__C__Cf"
    elif task == "cstr-hard":
        records = sealed_read(
            archive / "cstr-hard-latent-discovery-v1/evaluation.json"
        )["curves"]
        variant = "latent"
    elif task != "t2-easy":
        raise ValueError("Unknown historical comparison")
    curves = []
    for row in validation:
        key = row["trajectory_id"]
        if task == "t2-easy":
            forecasts = (
                archive
                / "t2-basal-equilibrium-20261130/official-validation/basal/forecasts"
            )
            item = sealed_read(forecasts / f"{key}.json")
            if (
                item["id"] != key
                or item["meal_rate"] != row["inputs"]["meal_rate_g_per_min"]
                or item["infusion_rate"] != row["inputs"]["insulin_pmol_per_kg_min"]
            ):
                raise ValueError("Different historical intervention")
            values = item["predicted"]
        else:
            item = records[key]
            if item["observed"] != row["targets"]["T"]:
                raise ValueError("Observed temperatures differ")
            y = item["predictions"][variant]
            values = {"T": y["values"] if isinstance(y, dict) else y}
        if item["time"] != row["time"]:
            raise ValueError("Historical times differ")
        curves.append(
            {
                "trajectory_id": key,
                "time": row["time"],
                "observed": row["targets"],
                "predicted": values,
            }
        )
    return curves


def refined(row: dict, validation: list[dict], fit: dict) -> dict:
    """Refine by another factor of four, keeping the selected vector unchanged."""
    names = sorted(fit["scales"])
    spec = row["spec"]
    model = solver._Rollout(spec["graph"], spec["formula"], names, 16)
    events = solver._rows(validation, "val")
    values = model.run(
        [model.record(r) for r in events],
        [fit["parameters"][p] for p in model.parameters],
    )
    traces = [
        {"predicted": dict(zip(names, y, strict=True)), "observed": r.targets}
        for r, (y, _) in zip(events, values, strict=True)
    ]
    return {
        "sixteen_substep_nmse": error(traces, fit["scales"])[0],
        "maximum_difference": {
            n: max(
                float(np.max(abs(c["predicted"][n] - np.array(a["predicted"][n]))))
                for c, a in zip(traces, row["curves"], strict=True)
            )
            for n in names
        },
    }


def paired(curves, previous, scales, reference):
    """Check comparable event identities and the historical normalization."""
    if len(curves) != len(previous) or not curves:
        raise ValueError("Missing historical forecasts")
    by_event = {}
    for a, b in zip(curves, previous, strict=True):
        if any(a[k] != b[k] for k in ("trajectory_id", "time", "observed")):
            raise ValueError("Mismatched public event")
        by_event[a["trajectory_id"]] = {
            "selected": error([a], scales)[0],
            "historical": error([b], scales)[0],
        }
    baseline = error(previous, scales)[0]
    if not isclose(baseline, reference, rel_tol=1e-8, abs_tol=1e-15):
        raise ValueError("Different historical score")
    return {"by_event": by_event, "recomputed_nmse": baseline}


def missing_interventions(row: dict, fit: dict, train: list[dict]) -> list[dict]:
    """Contrast training pairs changing one ignored input. Auxiliaries may differ."""
    parsed = solver._rows(train, "train")
    used = row["features"]["training"]["external_inputs_by_target"]
    ignored = set(parsed[0].inputs).difference(*used.values())
    if not ignored:
        return []
    spec = row["spec"]
    names = sorted(fit["scales"])
    model = solver._Rollout(spec["graph"], spec["formula"], names, 4)
    values = model.run(
        [model.record(r) for r in parsed],
        [fit["parameters"][p] for p in model.parameters],
    )
    comparisons = []
    for a, b in combinations(range(len(train)), 2):
        x, y = parsed[a], parsed[b]
        if (
            x.time != y.time
            or x.covariates != y.covariates
            or any(x.targets[k][0] != y.targets[k][0] for k in names)
            or any(x.auxiliaries[k][0] != y.auxiliaries[k][0] for k in x.auxiliaries)
        ):
            continue
        changes = {k for k in x.inputs if x.inputs[k] != y.inputs[k]}
        if len(changes) != 1 or not changes <= ignored:
            continue
        (driver,) = changes
        contrast = {}
        for i, k in enumerate(names):
            measured = np.subtract(y.targets[k], x.targets[k])
            j = int(np.argmax(abs(measured)))
            modeled = values[b][0][i] - values[a][0][i]
            contrast[k] = {
                "time": x.time[j],
                "observed": float(measured[j]),
                "predicted": float(modeled[j]),
            }
        comparisons.append(
            {
                "from": x.trajectory_id,
                "to": y.trajectory_id,
                "driver": driver,
                "changed_auxiliaries": sorted(
                    k for k in x.auxiliaries if x.auxiliaries[k] != y.auxiliaries[k]
                ),
                "targets": contrast,
            }
        )
    return comparisons


def audit(root: Path, archive: Path) -> dict:
    """Overlay reference trajectories only after checking the full discovery freeze."""
    _, receipts, frozen = run.verified(root)
    scores = sealed_read(root / "scores.json")
    if (
        scores["frozen_sha256"] != frozen["artifact_sha256"]
        or scores["test_data_opened"]
    ):
        raise ValueError("Wrong comparison record")
    curves, checks = {}, {}
    for row in scores["rows"]:
        if not row["chosen"] or row["validation_nmse"] is None:
            continue
        task = row["task"]
        if row["id"] != frozen["leaders"][task]:
            raise ValueError("Unexpected selection")
        validation = run.events(run.PUBLIC / run.TASKS[task], "val")
        if content_hash(validation) != scores["validation"][task]:
            raise ValueError("Validation data changed")
        previous = archived(task, archive, validation)
        fit = receipts[row["id"]]["fit"]
        checks[task] = paired(
            row["curves"], previous, fit["scales"], row["reference_nmse"]
        ) | refined(row, validation, fit)
        checks[task]["ignored_input_pairs"] = missing_interventions(
            row, fit, run.events(run.PUBLIC / run.TASKS[task], "train")
        )
        if task == "t2-easy":
            checks[task]["historical_meals"] = _meals(
                validation, previous, fit["scales"], row["spec"]
            )["meals"]
        curves[task] = previous
    return sealed_write(
        root / "overlays.json",
        {
            "scores_sha256": scores["artifact_sha256"],
            "curves": curves,
            "checks": checks,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.ROOT)
    parser.add_argument("--archive", type=Path, default=Path("output"))
    args = parser.parse_args()
    for name, results in audit(args.root, args.archive)["checks"].items():
        print(name, results)
