"""Fit the eligible staged-graph equations using the registered training-only budget."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.basin_construction_assessment import (
    COUPLED_QUOTES,
    contracts,
)
from autoformalism.research.preproposal_cases import BASIN
from autoformalism.research.preproposal_graph_repair import PASS
from autoformalism.research.trajectory_function_revision import _check_graph
from autoformalism.staged_topology import content_hash
from scripts import matched_equation_forecasts as fitting
from scripts import replay_staged_shape_bridge as bridge
from scripts import trajectory_functions as historical
from scripts.construction_functions import file_hash
from scripts.public_target_bounds import observed_target_bounds
from scripts.trajectory_function_intake import PUBLIC


def _bounds(brief: dict, dataset: str, public: Path = PUBLIC) -> dict:
    """Project the reviewed public storage bound onto the observed downstream depth."""
    bounds = observed_target_bounds(brief)
    if dataset != BASIN:
        return bounds
    prompt = (public / dataset / "proposer_prompt.txt").read_text()
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    target, _, _ = contracts(dataset, prompt, digest)
    quote = "The sole prediction target is downstream water depth `h_down`, in metres."
    if (
        brief["scientific_context"].strip() != prompt.strip()
        or quote not in " ".join(prompt.split())
        or {t.target_channel for t in target.targets} != {"h_down"}
        or set(bounds) != {"h_down"}
    ):
        raise ValueError(
            "Public target or storage requirement differs from the binding"
        )
    return {
        "h_down": {
            "lower": 0.0,
            "basis": "public_storage_and_depth",
            "public_prompt_sha256": digest,
            "declaration": quote,
            "requirement": COUPLED_QUOTES[3],
            "reason": (
                "With positive surveyed area, nonnegative stored volume requires "
                "nonnegative depth."
            ),
        }
    }


def _roster(replay: Path, source: dict) -> tuple[dict, list[dict]]:
    """Verify each graph and formula receipt against the completed admission replay."""
    plan = sealed_read(replay / "plan.json")
    summary = sealed_read(replay / "summary.json")
    if (
        plan["intake"] != historical.TRAIN
        or source["artifact_sha256"] != plan["intake"]
        or summary["plan"] != plan["artifact_sha256"]
        or plan["roster"] != [r["structure_sha256"] for r in source["graphs"]]
    ):
        raise ValueError("Training intake or admitted roster identity differs")
    rows = []
    for i, archived in enumerate(source["graphs"]):
        group = sealed_read(replay / f"graph-{i:02}.json")
        if group["upstream"] != content_hash([plan["artifact_sha256"], archived]):
            raise ValueError("Formula receipt does not belong to the admitted graph")
        row = group["result"]
        if any(
            row[k] != archived[k]
            for k in ("graph", "case", "structure_sha256", "dataset", "origin")
        ):
            raise ValueError("Graph changed since topology admission")
        if row["graph_gate"]["status"] != PASS and row["formulas"]:
            raise ValueError("A rejected graph cannot advance to fitting")
        if len(row["formulas"]) > len(fitting.SEEDS):
            raise ValueError("Too many candidates for the registered rank seeds")
        bounds = _bounds(source["cases"][row["case"]]["public_brief"], row["dataset"])
        rows.append(
            {
                "panel": f"graph-{i:02}",
                "receipt": group["artifact_sha256"],
                "row": row,
                "public_bounds": bounds,
                "bounds": sorted(k for k, v in bounds.items() if v["lower"] == 0.0),
            }
        )
    return summary, rows


def _panel(args: tuple) -> list[dict]:
    root, group, training, frozen = args
    row = group["row"]
    formulas = row["formulas"]
    slots = [
        f["formula"] if f["prefit"]["status"] == "eligible" else None for f in formulas
    ]
    panel, arm = group["panel"], row["origin"]
    if any(f is not None for f in slots):
        fitting.fit_arm(
            root,
            panel_id=panel,
            arm=arm,
            graph=row["graph"],
            train_rows=training,
            formulas=slots + [None] * (len(fitting.SEEDS) - len(slots)),
            nonnegative_targets=group["bounds"],
        )
    results = []
    for i, f in enumerate(formulas):
        record = {
            "panel": panel,
            "case": row["case"],
            "dataset": row["dataset"],
            "origin": arm,
            "structure_sha256": row["structure_sha256"],
            "rank": i,
            "seed": fitting.SEEDS[i],
            "formula_id": f["formula_id"],
            "constrained_targets": group["bounds"],
            "prefit_status": f["prefit"]["status"],
        }
        if slots[i] is None:
            results.append(
                record | {"status": "excluded_before_fit", "training_nmse": None}
            )
            continue
        receipt = sealed_read(root / "fits" / panel / arm / f"{i}.json")
        result = receipt["result"]
        record.update(
            fit_receipt=receipt["artifact_sha256"],
            status=result["status"],
            training_nmse=result.get("training_nmse"),
            per_target_nmse=result.get("per_target_nmse"),
            evaluations=result.get("evaluations"),
            negative_samples=result.get("negative_samples"),
            minimum_prediction=result.get("minimum_prediction"),
            reason=result.get("reason"),
            maximum_scaled_grid_difference=result.get("maximum_scaled_grid_difference"),
        )
        if result["status"] == "fitted":
            graph = row["graph"] | {"sources": result["effective_sources"]}
            check = _check_graph(
                graph,
                frozen,
                "Check the fitted dependencies on the same training events.",
            )
            record["fitted_graph_status"] = check["status"]
            record["fitted_graph_issues"] = check.get("reason") or check.get(
                "missing_selected_or_required", []
            )
        results.append(record)
    return results


def run(replay: Path, root: Path, workers: int = 1) -> dict:
    """Fit each admitted slot at most once; preserve the original rank and seed."""
    if workers < 1 or replay.resolve() == root.resolve():
        raise ValueError("Use positive workers and a separate fitting directory")
    source = sealed_read(bridge.TRAINING)
    summary, groups = _roster(replay, source)
    with _lock(root / "run-lock"):
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "staged-shape-training-fit-2",
                "replay": summary["artifact_sha256"],
                "intake": historical.TRAIN,
                "budget": fitting.BUDGET,
                "seeds": list(fitting.SEEDS),
                "groups": [
                    {k: g[k] for k in ("panel", "receipt", "public_bounds", "bounds")}
                    for g in groups
                ],
                "runner": file_hash(Path(__file__)),
                "fit_runtime": file_hash(Path(fitting.__file__)),
            },
        )
        args = [
            (
                root,
                g,
                source["train"][g["row"]["dataset"]],
                historical.training_case(source, g["row"]),
            )
            for g in groups
        ]
        if workers == 1:
            panels = list(map(_panel, args))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                panels = list(pool.map(_panel, args))
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "rows": [r for p in panels for r in p],
                "new_provider_calls": 0,
                "validation_data_opened": False,
                "test_data_opened": False,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=bridge.DEFAULT)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("output/staged-shape-training-fit-20261211-r2"),
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(
        json.dumps(run(args.replay, args.root, args.workers), indent=2, sort_keys=True)
    )
