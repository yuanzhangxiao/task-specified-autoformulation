"""Replay the signed public pathways of fitted staged equations on training data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from importlib.metadata import version
from math import isclose
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.rebuttal.staged_topology_campaign import runtime_source_hash
from autoformalism.research import freeze_contract as release
from autoformalism.research import trajectory_function_fitting as rollout
from autoformalism.research.fitted_direction_audit import load_direction_rules
from autoformalism.research.pathway_public_contract import load_pathway_contract
from autoformalism.research.preproposal_graph_repair import PASS
from autoformalism.research.staged_fitted_direction import audit_staged_directions
from autoformalism.research.trajectory_function_revision import _check_graph
from autoformalism.staged_topology import content_hash
from scripts import (
    matched_direction_intake,
    staged_direction_intake,
)
from scripts.construction_functions import file_hash
from scripts.run_public_cstr_discovery import checkpoint
from scripts.run_public_freeze_rehearsal import PUBLIC

ROOT = Path("output/staged-direction-replay-20261211")
SETTINGS = Path("configs/pathway_construction_rehearsal_v2.json")


def verified_partition(training: list[dict], packet: Path, contract: dict) -> None:
    """Verify public times, target histories and forcing on both releases."""
    current = release.load_events(packet, "train", contract)
    checked = rollout._rows(training, "train")
    if set(current) != {r.trajectory_id for r in checked}:
        raise ValueError("Archived and current training events differ")
    for row in checked:
        public = current[row.trajectory_id]
        archived = row.model_dump(mode="json")
        if (
            set(row.inputs) != set(contract["external_inputs"])
            or set(row.auxiliaries) != set(contract["auxiliaries"])
            or row.covariates
            or archived["time"] != public["time"]
            or archived["targets"] != public["targets"]
            or archived["inputs"] | archived["auxiliaries"] != public["supplied"]
        ):
            raise ValueError(f"Training data differ on {row.trajectory_id}")


def verified_rollout(row: dict, training: list[dict], curves: bool = False) -> dict:
    """Replay both original training grids at the saved parameter vector."""
    fit = row["fit"]
    names = sorted(fit["scales"])
    scored = rollout._check_grid(
        row["graph"],
        row["formula"],
        rollout._rows(training, "train"),
        fit["parameters"],
        names,
        np.array([fit["scales"][t] for t in names]),
        curves=curves,
    )
    if (
        scored["status"] != "scored"
        or not isclose(
            scored["pooled_nmse"], fit["training_nmse"], rel_tol=1e-8, abs_tol=1e-10
        )
        or any(
            not isclose(
                scored["per_target_nmse"][t],
                fit["per_target_nmse"][t],
                rel_tol=1e-8,
                abs_tol=1e-10,
            )
            for t in names
        )
        or any(scored["negative_samples"][t] for t in fit["constrained_targets"])
    ):
        raise ValueError(
            f"Training fit or domain check did not reproduce for {row['id']}"
        )
    return scored


def meal_effects(entry: dict, training: list, original: list, rule: dict) -> dict:
    """Remove each active recorded meal and replay with the same initial information."""
    source, target = rule["source"], rule["target"]
    fit = entry["fit"]
    names = sorted(fit["scales"])
    target_index = names.index(target)
    scales = np.array([fit["scales"][n] for n in names])
    models = [
        rollout._Rollout(entry["graph"], entry["formula"], names, n) for n in (2, 4)
    ]
    params = [fit["parameters"][n] for n in models[0].parameters]
    ref = {r["trajectory_id"]: r["predicted"][target] for r in original}
    effects = {}
    for event in rollout._rows(training, "train"):
        values = event.inputs[source]
        if values[0] != 0 or min(values) < 0 or max(values) == 0:
            continue
        key = event.trajectory_id
        zero = event.model_copy(
            update={"inputs": event.inputs | {source: [0.0] * len(values)}}
        )
        record = {
            "dose_g": float(np.trapezoid(values, event.time)),
            "status": "unresolved",
        }
        effects[key] = record
        try:
            pairs = [m.run([m.record(event), m.record(zero)], params) for m in models]
        except ArithmeticError as exc:
            record["reason"] = str(exc)
            continue
        coarse_base, coarse_zero = (y for y, _ in pairs[0])
        base, without = (y for y, _ in pairs[1])
        if not np.allclose(base[target_index], ref[key], rtol=1e-10, atol=1e-10):
            raise ValueError("Recorded-schedule forecast changed during paired replay")
        delta = base[target_index] - without[target_index]
        coarse_delta = coarse_base[target_index] - coarse_zero[target_index]
        gap = float(np.max(np.abs(delta - coarse_delta)))
        peak = float(np.max(np.abs(delta)))
        record["maximum_effect_grid_difference"] = gap
        if np.max(
            np.abs((coarse_zero - without) / scales[:, None])
        ) > 0.01 or gap > max(0.01 * peak, 1e-8 * scales[target_index]):
            record["reason"] = (
                "Grid refinement did not reproduce the conditional effect"
            )
            continue
        record.update(
            status="scored",
            terminal_delta=float(delta[-1]),
            peak_abs_delta=peak,
            counterfactual_domain_passed=all(
                min(
                    np.min(coarse_zero[names.index(t)]), np.min(without[names.index(t)])
                )
                >= -1e-10
                for t in fit["constrained_targets"]
            ),
        )
    return effects


def effective_graph(row: dict, contract: dict, frozen: dict) -> dict:
    """Check all present-day public paths and replay the earlier staged graph gate."""
    graph, fit = row["graph"], row["fit"]
    sources = rollout._effective_sources(graph, row["formula"], fit["parameters"])
    if sources != fit["effective_sources"]:
        raise ValueError("Stored fitted dependencies failed to reproduce")
    actual = graph | {"sources": sources}
    gate = _check_graph(
        actual, frozen, "Check every target on the frozen training events."
    )
    described = {
        "rhs_sources": sources,
        "latent_states": sorted(
            set(graph["variable_types"]) - set(contract["targets"])
        ),
        "target_kinds": {t: graph["variable_types"][t] for t in contract["targets"]},
    }
    public = release.audit_structure(contract, described)
    return {
        "staged_graph": gate["status"],
        "public_paths": public,
        "valid": gate["status"] == PASS and public["valid"],
    }


def assess_slot(
    row: dict, training: list[dict], contract: dict, rules: list[dict], frozen: dict
) -> dict:
    """Record pre-fit, fitted-graph and direction checks for one slot."""
    out = {
        k: row[k]
        for k in (
            "id",
            "cohort",
            "case",
            "origin",
            "panel",
            "rank",
            "seed",
            "formula_id",
            "status",
            "prefit_status",
            "fit_receipt_sha256",
        )
    }
    out["target_types"] = {
        t: row["graph"]["variable_types"][t] for t in contract["targets"]
    }
    out["graph_sha256"] = content_hash(row["graph"])
    if row["status"] != "fitted":
        return out
    scores = verified_rollout(row, training)
    graph = effective_graph(row, contract, frozen)
    audit = audit_staged_directions(
        row["graph"],
        row["formula"],
        row["fit"],
        training,
        rules,
        row["assigned_memories"],
    )
    eligible = row["prefit_status"] == "eligible" and graph["valid"]
    return out | {
        "training_nmse": scores["pooled_nmse"],
        "per_target_nmse": scores["per_target_nmse"],
        "maximum_scaled_grid_difference": scores["maximum_scaled_grid_difference"],
        "graph_check": graph,
        "directions": audit,
        "structurally_eligible": eligible,
        "eligible_and_signed": eligible and audit["status"] == "pass",
    }


def summarize(rows: list[dict], limit: float) -> dict:
    fitted = [r for r in rows if r["status"] == "fitted"]
    structural = [r for r in fitted if r["structurally_eligible"]]
    signed = [r for r in structural if r["eligible_and_signed"]]

    def best(items):
        if not items:
            return None
        item = min(items, key=lambda r: (r["training_nmse"], r["id"]))
        return {"id": item["id"], "training_nmse": item["training_nmse"]}

    return {
        "slots": len(rows),
        "graphs": len({r["graph_sha256"] for r in rows}),
        "fit_statuses": dict(Counter(r["status"] for r in rows)),
        "prefit_statuses": dict(Counter(r["prefit_status"] for r in rows)),
        "fitted": len(fitted),
        "structurally_eligible": len(structural),
        "signed_all_fits": dict(Counter(r["directions"]["status"] for r in fitted)),
        "signed_after_structure": dict(
            Counter(r["directions"]["status"] for r in structural)
        ),
        "both_signed_and_structural": len(signed),
        "also_within_training_nmse_reference": sum(
            r["training_nmse"] <= limit for r in signed
        ),
        "best_fit": best(fitted),
        "best_eligible_and_signed": best(signed),
    }


def run(root: Path) -> dict:
    """Audit the two full, sealed rosters without fitting or opening validation."""
    cfg = json.loads(SETTINGS.read_text())
    packet = PUBLIC / cfg["tasks"]["t2-easy"]
    contract = load_pathway_contract(packet, cfg["reviewed_profiles"]["t2-easy"])
    rules = load_direction_rules(contract)
    cohorts = [
        staged_direction_intake.load_bridge(),
        matched_direction_intake.load_matched(),
    ]
    for c in cohorts:
        if c["dataset"] != contract["benchmark_id"]:
            raise ValueError("Cohort does not belong to this public contract")
        verified_partition(c["training"], packet, contract)
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "staged-fitted-direction-replay-1",
            "contract": contract,
            "rules": rules,
            "cohorts": {
                c["cohort"]: {
                    "provenance": c["provenance"],
                    "training": content_hash(c["training"]),
                    "roster": content_hash(c["rows"]),
                }
                for c in cohorts
            },
            "source": runtime_source_hash(),
            "settings": file_hash(SETTINGS),
            "scripts": {
                p.name: file_hash(p)
                for p in [
                    Path(__file__),
                    Path(staged_direction_intake.__file__),
                    Path(matched_direction_intake.__file__),
                    Path(__file__).with_name("run_public_cstr_discovery.py"),
                ]
            },
            "versions": {
                k: version(k) for k in ("casadi", "numpy", "scipy", "pydantic")
            },
        },
    )
    rows, summaries, displayed = [], {}, []
    curves, models, effects = {}, {}, {}
    meal_rule = next(r for r in rules if r["id"] == "meal_pathway")
    for c in cohorts:
        group = []
        for entry in c["rows"]:
            key = content_hash([plan["artifact_sha256"], c["cohort"], entry["id"]])
            row = checkpoint(
                root,
                f"slots/{key}",
                key,
                lambda e=entry,
                events=c["training"],
                case=c["cases"][entry["case"]]: assess_slot(
                    e, events, contract, rules, case
                ),
            )
            group.append(row)
        summary = summarize(group, cfg["max_mean_nmse"])
        summaries[c["cohort"]] = summary
        # Display both bridge fits and the lowest-error qualifying historical fit.
        ids = (
            [r["id"] for r in group if r["status"] == "fitted"]
            if c is cohorts[0]
            else [summary["best_eligible_and_signed"]["id"]]
            if summary["best_eligible_and_signed"]
            else []
        )
        for entry in c["rows"]:
            if entry["id"] in ids:
                scored = verified_rollout(entry, c["training"], curves=True)
                curves[entry["id"]] = scored["curves"]
                effects[entry["id"]] = meal_effects(
                    entry, c["training"], scored["curves"], meal_rule
                )
                models[entry["id"]] = {
                    "equations": entry["formula"]["equations"],
                    "initializers": entry["formula"]["initializers"],
                    "parameters": entry["fit"]["parameters"],
                }
        displayed.extend(ids)
        rows.extend(group)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate fitted slot identity")
    plot = sealed_write(
        root / "curves.json",
        {
            "plan": plan["artifact_sha256"],
            "curves": curves,
            "models": models,
            "meal_effects": effects,
            "inputs": {r["trajectory_id"]: r["inputs"] for r in cohorts[0]["training"]},
        },
    )
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "summaries": summaries,
            "rows": rows,
            "training_nmse_reference": cfg["max_mean_nmse"],
            "displayed": displayed,
            "curves_sha256": plot["artifact_sha256"],
            "new_fits": 0,
            "provider_calls": 0,
            "validation_opened": False,
            "test_opened": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    with _lock(args.root):
        result = run(args.root)
    print(json.dumps(result["summaries"], indent=2))
