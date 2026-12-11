"""Read every registered T2 fit in the November matched nonnegative experiment."""

from __future__ import annotations

from math import isfinite
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import matched_nonnegative_forecast as matched
from scripts import matched_topology_forecast as original
from scripts import topology_forecast_eligible as eligibility
from scripts import topology_forecast_fit as adapter

DEFAULT = original.ROOT / "output/matched-nonnegative-forecast-20261124"
TRAINING = adapter.INPUTS / "train.json"
COHORT = "matched-nonnegative"
DATASET = "phase_c_dalla_man_t2_canonical_named_easy_rates_v1"
# This training-only freeze links all 96 archived endpoint receipts.
TRAINING_FREEZE = "28814ef9469877655b6ad2d9a1eb68f9d775c27f1c1a44b44602f8fd48cb2e45"


def _verify_fit(result: dict, formula: dict, graph: dict, budget: dict) -> None:
    """Bind saved coefficients to the exact equations, graph and charged fit slot."""
    if (
        result["formula_sha256"] != content_hash(formula)
        or result["graph_sha256"] != content_hash(graph)
        or result["budget"] != budget
        or not 0 <= result["evaluations"] <= budget["max_evaluations"]
        or not 0 < result["starts_attempted"] <= budget["starts"]
    ):
        raise ValueError("Fit does not match its registered formula, graph or budget")
    parameters = result["parameters"]
    if set(parameters) != set(formula["parameters"]) or not all(
        isfinite(v) for v in parameters.values()
    ):
        raise ValueError("Saved vector is incomplete or nonfinite")


def load_matched(root: Path = DEFAULT, training_path: Path = TRAINING) -> dict:
    """Load training observations, graph assignments and all original fit outcomes.

    The original experiment fitted every slot, including equations with a pre-fit
    contradiction. Keep that flag beside each vector so the new direction check
    cannot upgrade an excluded equation.
    """
    plan = sealed_read(root / "plan.json")
    if plan["artifact_sha256"] != matched.LEGACY_PLAN:
        raise ValueError("Expected the registered November nonnegative fitting plan")
    frozen = sealed_read(root / "eligibility-freeze.json")
    if (
        frozen["artifact_sha256"] != TRAINING_FREEZE
        or frozen["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError(
            "The training endpoint roster differs from its registered freeze"
        )
    training = sealed_read(training_path)
    if training["artifact_sha256"] != adapter.TRAIN:
        raise ValueError("Incorrect public training intake")
    cohort = plan["cohort"]
    events = training["train"][DATASET]
    expected_data = cohort["training_trajectory_sha256"][DATASET]
    ids = [r["trajectory_id"] for r in events]
    if (
        content_hash(events) != expected_data
        or len(set(ids)) != len(ids)
        or any(not k.startswith("train_") for k in ids)
    ):
        raise ValueError("Training trajectories differ from the fitted observations")

    rows, cases, seen = [], {}, set()
    for slot in plan["slots"]:
        key = slot["fit_key"]
        row = cohort["rows"][slot["graph_index"]]
        case_id = row["case"]
        case = cohort["cases"][case_id]
        if (
            key in seen
            or row["dataset"] != DATASET
            or case["evidence"]["split"] != "train"
        ):
            raise ValueError("Duplicate slot or incorrect dataset or split")
        seen.add(key)
        if case_id not in cases:
            cases[case_id] = case | {
                "evidence": case["evidence"] | {"trajectories": events}
            }
        graph, formula = row["graph"], slot["formula"]
        record = original._receipt(root, slot, plan["artifact_sha256"])
        if (
            record["fit_key"] != key
            or record["formula"] != formula
            or record["artifact_sha256"] != frozen["fit_receipts"][key]
        ):
            raise ValueError(f"Fit {key} differs from the frozen training endpoint")
        result = record["result"]
        if result["status"] == "fitted":
            _verify_fit(
                result, formula, graph, plan["fit_budget"] | {"seed": slot["seed"]}
            )
        prefit = slot["prefit"]
        rows.append(
            {
                "id": f"{COHORT}-{key}",
                "cohort": COHORT,
                "case": case_id,
                "panel": f"graph-{slot['graph_index']:03d}",
                "origin": row["arm"],
                "rank": slot["rank"],
                "seed": slot["seed"],
                "formula_id": content_hash(formula),
                "graph": graph,
                "formula": formula,
                "fit": result if result["status"] == "fitted" else None,
                "status": result["status"],
                "assigned_memories": case["mechanism_bindings"],
                "fit_receipt_sha256": record["artifact_sha256"],
                "graph_id": row["graph_id"],
                "prefit_status": prefit["status"],
                "historical_eligible": eligibility.qualifies(prefit, result),
            }
        )
    if seen != set(frozen["fit_receipts"]):
        raise ValueError("Missing registered fit slots")
    return {
        "cohort": COHORT,
        "dataset": DATASET,
        "rows": rows,
        "training": events,
        "cases": cases,
        "provenance": {
            "plan_sha256": plan["artifact_sha256"],
            "training_freeze_sha256": frozen["artifact_sha256"],
            "training_intake_sha256": training["artifact_sha256"],
            "training_trajectory_sha256": expected_data,
            "fit_budget": plan["fit_budget"],
            "historical_rule": eligibility.RULE,
            "split": "train",
        },
    }
