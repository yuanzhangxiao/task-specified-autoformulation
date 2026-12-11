"""Load a complete staged construction and training-fit roster."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.preproposal_cases import T2
from autoformalism.research.trajectory_function_fitting import validate_formula
from autoformalism.staged_topology import content_hash
from scripts import fit_staged_shape_bridge as bridge
from scripts import replay_staged_shape_bridge as replay_bridge

BRIDGE = replay_bridge.DEFAULT
FIT = Path("output/staged-shape-training-fit-20261211-r2")
TRAINING = replay_bridge.TRAINING
COHORT = "staged-shape-bridge"


def _arm(fitting: Path, group: dict, plan: dict, training: list[dict]) -> dict | None:
    """Verify which equation slots were admitted and the events used to fit them."""
    row = group["row"]
    slots = [
        f["formula"] if f["prefit"]["status"] == "eligible" else None
        for f in row["formulas"]
    ]
    if all(f is None for f in slots):
        return None
    panel, origin = group["panel"], row["origin"]
    folder = fitting / "fit_plans" / panel
    common = sealed_read(folder / "common.json")
    arm = sealed_read(folder / f"{origin}.json")
    expected = {
        "panel_id": panel,
        "budget": plan["budget"],
        "seeds": plan["seeds"],
        "bounds": group["bounds"],
        "graph_sha256": content_hash(row["graph"]),
        "training_ids": [r["trajectory_id"] for r in training],
        "train_sha256": content_hash(training),
    }
    slots += [None] * (len(plan["seeds"]) - len(slots))
    if (
        any(common[k] != v for k, v in expected.items())
        or arm["common"] != common["artifact_sha256"]
        or arm["arm"] != origin
        or arm["formulas"] != slots
    ):
        raise ValueError(
            "Fitting inputs differ from the graph, formulas or training events"
        )
    return arm


def _fit_result(
    path: Path, arm: dict | None, record: dict, graph: dict, formula: dict
) -> tuple[dict | None, str | None]:
    """Bind a fitted vector to its exact equations and slot."""
    rank = record["rank"]
    if record["prefit_status"] != "eligible":
        if record["status"] != "excluded_before_fit" or record.get("fit_receipt"):
            raise ValueError("A pre-fit exclusion claims a fitted result")
        return None, None
    if arm is None:
        raise ValueError("Missing fitting plan for an eligible slot")
    receipt = sealed_read(path)
    fit = receipt["result"]
    if (
        receipt["plan"] != arm["artifact_sha256"]
        or receipt["slot"] != rank
        or receipt["artifact_sha256"] != record["fit_receipt"]
        or fit["status"] != record["status"]
        or fit.get("training_nmse") != record["training_nmse"]
    ):
        raise ValueError("Fit receipt does not match the recorded training outcome")
    if fit["status"] == "fitted" and (
        fit["graph_sha256"] != content_hash(graph)
        or fit["formula_sha256"] != content_hash(validate_formula(graph, formula))
        or set(fit["parameters"]) != set(formula["parameters"])
    ):
        raise ValueError("Fitted vector belongs to a different graph or formula")
    return fit, receipt["artifact_sha256"]


def load_bridge(
    replay: Path = BRIDGE,
    fitting: Path = FIT,
    intake: Path = TRAINING,
    dataset: str = T2,
) -> dict:
    """Read the full roster and training-only receipts, including failures."""
    source = sealed_read(intake)
    upstream, groups = bridge._roster(replay, source)
    plan = sealed_read(fitting / "plan.json")
    summary = sealed_read(fitting / "summary.json")
    expected_groups = [
        {k: g[k] for k in ("panel", "receipt", "public_bounds", "bounds")}
        for g in groups
    ]
    if (
        plan["protocol"] != "staged-shape-training-fit-2"
        or plan["intake"] != source["artifact_sha256"]
        or plan["replay"] != upstream["artifact_sha256"]
        or plan["groups"] != expected_groups
        or summary["plan"] != plan["artifact_sha256"]
        or summary["test_data_opened"] is not False
        or summary["validation_data_opened"] is not False
    ):
        raise ValueError("Staged fit plan does not match the training-only source")
    training = source["train"][dataset]
    bridge.fitting.rollout._rows(training, "train")
    records = {
        (r["panel"], r["rank"]): r for r in summary["rows"] if r["dataset"] == dataset
    }
    if len(records) != sum(r["dataset"] == dataset for r in summary["rows"]):
        raise ValueError("Duplicate slot in the staged training-fit summary")

    rows = []
    for group in groups:
        row = group["row"]
        if row["dataset"] != dataset:
            continue
        panel, origin, case = group["panel"], row["origin"], row["case"]
        memories = source["cases"][case].get("mechanism_bindings", [])
        if row["assigned_memories"] != memories:
            raise ValueError(
                "Assigned memories differ from the original staged inventory"
            )
        graph = row["graph"]
        arm = _arm(fitting, group, plan, training)
        for rank, item in enumerate(row["formulas"]):
            record = records.pop((panel, rank), {})
            expected = {
                "case": case,
                "origin": origin,
                "structure_sha256": row["structure_sha256"],
                "seed": plan["seeds"][rank],
                "formula_id": item["formula_id"],
                "prefit_status": item["prefit"]["status"],
            }
            if any(record.get(k) != v for k, v in expected.items()):
                raise ValueError(
                    "Training-fit summary omits or changes a registered slot"
                )
            fit, digest = _fit_result(
                fitting / "fits" / panel / origin / f"{rank}.json",
                arm,
                record,
                graph,
                item["formula"],
            )
            rows.append(
                {
                    **record,
                    "cohort": COHORT,
                    "id": f"{COHORT}-{panel}-{origin}-rank{rank}",
                    "graph": graph,
                    "formula": item["formula"],
                    "fit": fit,
                    "assigned_memories": memories,
                    "fit_receipt_sha256": digest,
                    "historical_eligible": record.get("fitted_graph_status")
                    == bridge.PASS,
                }
            )
    if records or not rows:
        raise ValueError("Unexpected or empty dataset roster in the fit summary")
    return {
        "cohort": COHORT,
        "dataset": dataset,
        "rows": rows,
        "training": training,
        "cases": {
            case: bridge.historical.training_case(
                source, {"case": case, "dataset": dataset}
            )
            for case in sorted({r["case"] for r in rows})
        },
        "provenance": {
            "fit_plan_sha256": plan["artifact_sha256"],
            "fit_summary_sha256": summary["artifact_sha256"],
            "replay_summary_sha256": upstream["artifact_sha256"],
            "train_intake_sha256": source["artifact_sha256"],
            "trajectories_sha256": content_hash(training),
            "training_ids": [r["trajectory_id"] for r in training],
            "budget": plan["budget"],
            "graph_selection": "All equation slots on the archived graph portfolio.",
        },
    }
