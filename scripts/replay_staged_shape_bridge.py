"""Replay staged graph admission and equation construction on training events."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.rebuttal.staged_topology_campaign import runtime_source_hash
from autoformalism.research.preproposal_graph_repair import PASS
from autoformalism.research.shape_equation_nomination import build_shape_shortlist
from autoformalism.research.trajectory_function_fitting import validate_formula
from autoformalism.research.trajectory_function_revision import _check_graph
from autoformalism.staged_topology import content_hash
from scripts import topology_forecast_fit as adapter
from scripts import trajectory_functions as historical
from scripts.construction_functions import file_hash
from scripts.run_public_cstr_discovery import checkpoint

DEFAULT = Path("output/staged-shape-replay-20261211-r2")
TRAINING = adapter.INPUTS / "train.json"


def inspect_graph(row: dict, frozen: dict) -> dict:
    """Recheck each admitted topology, then screen each complete equation set."""
    evidence = frozen["evidence"]
    training = evidence["trajectories"]
    if (
        evidence["split"] != "train"
        or not training
        or any(not ev["trajectory_id"].startswith("train_") for ev in training)
    ):
        raise ValueError("Expected registered training events only")
    graph = row["graph"]
    assessed = _check_graph(graph, frozen, "Replay the previously admitted inventory.")
    gate = {
        k: assessed[k]
        for k in ("status", "public_graph_check", "reason")
        if k in assessed
    }
    result = {
        "case": row["case"],
        "dataset": row["dataset"],
        "origin": row["origin"],
        "structure_sha256": row["structure_sha256"],
        "graph": graph,
        "graph_gate": gate,
        "algebraic_targets": sorted(
            n
            for n in evidence["context"]["targets"]
            if graph["variable_types"][n] == "algebraic"
        ),
        "formulas": [],
        "variable_provenance": frozen["provenance"],
        "measured_checks": {
            name: v["status"] for name, v in assessed.get("training_checks", {}).items()
        },
        "assigned_memories": frozen.get("mechanism_bindings", []),
    }
    if assessed["status"] != PASS:
        return result
    if assessed["structure_sha256"] != row["structure_sha256"]:
        raise ValueError("The re-admitted graph differs from its archived identity")
    menu = build_shape_shortlist(
        graph,
        training,
        time_symbol=evidence["context"]["time_symbol"],
        interpolation=evidence["contract"]["interpolation"],
    )
    result["shape_evidence"] = menu["evidence"]
    for formula, families in zip(
        menu["candidates"], menu["candidate_families"], strict=True
    ):
        # Requires every named source, initializer, and differential/algebraic equation.
        parsed = validate_formula(graph, formula)
        prefit = adapter.prefit(row, parsed)
        formula_id = content_hash(
            {
                "graph": graph,
                "equations": parsed["equations"],
                "initializers": parsed["initializers"],
                "parameter_names": sorted(parsed["parameters"]),
            }
        )
        result["formulas"].append(
            {
                "formula_id": formula_id,
                "formula": parsed,
                "families": families,
                "form": "affine"
                if all(f == "affine" for f in families.values())
                else "nonlinear",
                "prefit": prefit,
            }
        )
    return result


def summarize(rows: list[dict]) -> dict:
    """Count exact equation sets independent of starting coefficient values."""
    totals = {}
    for origin in sorted({r["origin"] for r in rows}):
        group = [r for r in rows if r["origin"] == origin]
        formulas = [f for row in group for f in row["formulas"]]
        eligible = {
            f["formula_id"]: f for f in formulas if f["prefit"]["status"] == "eligible"
        }
        totals[origin] = {
            "graphs": len(group),
            "admitted_graphs": sum(r["graph_gate"]["status"] == PASS for r in group),
            "graphs_with_eligible_equations": sum(
                any(f["prefit"]["status"] == "eligible" for f in r["formulas"])
                for r in group
            ),
            "complete_formulas": len(formulas),
            "prefit_status_counts": dict(
                Counter(f["prefit"]["status"] for f in formulas)
            ),
            "distinct_eligible_formulas": len(eligible),
            "eligible_by_form": dict(Counter(f["form"] for f in eligible.values())),
        }
    return totals


def run(root: Path) -> dict:
    """Use the entire prior training-only six-graph roster without reselection."""
    source = sealed_read(TRAINING)
    if source["artifact_sha256"] != historical.TRAIN:
        raise ValueError("Registered training intake differs")
    with _lock(root / "run-lock"):
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "staged-shape-bridge-replay-1",
                "intake": historical.TRAIN,
                "roster": [r["structure_sha256"] for r in source["graphs"]],
                "formula_gate": (
                    "Fixed graph, transfer balance and registered pointwise checks."
                ),
                "source": runtime_source_hash(),
                "scripts": {
                    Path(m.__file__).name: file_hash(Path(m.__file__))
                    for m in (historical, adapter)
                },
                "runner": file_hash(Path(__file__)),
                "versions": {n: version(n) for n in ("numpy", "scipy", "pydantic")},
            },
        )
        results = []
        for i, row in enumerate(source["graphs"]):
            frozen = historical.training_case(source, row)
            # The old formula gate restores its own authenticated training packet.
            if frozen != adapter._training(row["case"], row["dataset"]):
                raise ValueError("Admission and equation checks use different evidence")
            results.append(
                checkpoint(
                    root,
                    f"graph-{i:02}",
                    content_hash([plan["artifact_sha256"], row]),
                    lambda row=row, frozen=frozen: inspect_graph(row, frozen),
                )
            )
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "by_origin": summarize(results),
                "by_dataset_and_origin": {
                    ds: summarize([row for row in results if row["dataset"] == ds])
                    for ds in sorted(source["train"])
                },
                "graphs": [
                    {
                        k: row[k]
                        for k in (
                            "case",
                            "dataset",
                            "origin",
                            "structure_sha256",
                            "graph_gate",
                            "algebraic_targets",
                        )
                    }
                    for row in results
                ],
                "training_events_by_dataset": {
                    ds: len(rows) for ds, rows in source["train"].items()
                },
                "whole_trajectory_fits": 0,
                "new_provider_calls": 0,
                "validation_data_opened": False,
                "test_data_opened": False,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    print(json.dumps(run(parser.parse_args().root), indent=2))
