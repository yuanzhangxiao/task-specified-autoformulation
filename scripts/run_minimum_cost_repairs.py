"""Find and verify all simplest forecast-adequate repairs on public training events."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement
from pathlib import Path
from statistics import fmean

import numpy as np
import scipy

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.judging import hybrid
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import local_scalar_extension as extension
from autoformalism.research import minimum_cost_repair as search
from autoformalism.research import scalar_repair_cost as edits
from autoformalism.research import scalar_repair_obligations as obligations
from autoformalism.staged_topology import content_hash
from scripts import run_finite_shape_revision as fixed

DEFAULT_ROOT = Path("output/simplest-adequate-repair-training-v1")
MAX_COST = 4
EXTENSION_COST = {"scalar": 0, "product": 1, "lag": 4}


def terms(records: list[dict]) -> tuple:
    """Read the basis from public scalar models or unfitted catalogue entries."""
    return tuple(fixed.scalar.Term(t["kind"], tuple(t["channels"])) for t in records)


def catalogue(
    parent: dict, names: list[str], units: dict, radius: int
) -> tuple[dict, dict]:
    """Enumerate every affine support and up to one extra law in the edit ball."""
    if type(radius) is not int or radius < 0:
        raise ValueError("The edit radius must be a nonnegative integer")
    target = parent["target"]
    bases, _ = fixed.screening.enumerate_supports(
        target, names, units, allow_increments=True
    )
    carriers, entries = {}, {}
    operators = [("scalar", ())]
    operators += [("product", pair) for pair in combinations_with_replacement(names, 2)]
    operators += [("lag", (name,)) for name in names]
    for basis in [(), *bases]:
        edit = edits.minimum_scalar_edits(terms(parent["terms"]), basis)
        if edit["cost"] > radius:
            continue
        key = (
            "+".join(f"{t.kind}({','.join(t.channels)})" for t in basis) or "zero_drift"
        )
        sources = {v for t in basis for v in t.channels} - {target}
        carriers[key] = {
            "cost": edit["cost"],
            "terms": [{"kind": t.kind, "channels": list(t.channels)} for t in basis],
        }
        for kind, drivers in operators:
            cost = edit["cost"] + EXTENSION_COST[kind]
            if cost <= radius:
                name = key if kind == "scalar" else f"{key}|{kind}({','.join(drivers)})"
                entries[name] = {
                    "carrier": key,
                    "kind": kind,
                    "drivers": list(drivers),
                    "cost": cost,
                    "sources": sorted(sources | set(drivers)),
                }
    if parent["id"] not in entries or entries[parent["id"]]["cost"] != 0:
        raise ValueError("Expected a canonical scalar parent in the registered grammar")
    return carriers, entries


def experiment(
    root: Path, public: Path, *, radius: int = MAX_COST, verify: bool = False
) -> dict:
    """Fit by edit cost and confirm every tied repair after sealing the selection."""
    if type(radius) is not int or radius < 0:
        raise ValueError("The edit radius must be a nonnegative integer")
    target, units = fixed.pilot.metadata(public)
    spec = read_seal(public / "specification.json")
    prompt = spec["public_prompt"]
    if "continuous piecewise-linear" not in prompt:
        raise ValueError(
            "The scalar rollout requires continuous piecewise-linear inputs"
        )
    rows = fixed.pilot.load_rows(public, "train")
    ids = sorted(rows)
    if len(ids) != 16:
        raise ValueError("This rehearsal requires sixteen public training events")
    fitting = [rows[k] for k in ids[::2]]
    selection, confirmation = ids[1::4], ids[3::4]
    names = sorted(fitting[0]["supplied"])
    scale = float(np.std(np.concatenate([r["targets"][target] for r in fitting])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected positive finite fitting target variance")
    exact = (
        spec.get("noise_sd_fraction") == 0
        and spec.get("initial_observation_noise") == 0
    )
    public_roles = obligations.public_obligations(prompt)
    sources = [
        Path(m.__file__)
        for m in (
            fixed,
            fixed.pilot,
            fixed.scalar,
            fixed.screening,
            fixed.shapes,
            edits,
            extension,
            search,
            fixed.selector,
            fixed.nonlinear,
            fixed.latent,
            fixed.affine_direction_certificate,
            fixed.ordered_driver_certificate,
            hybrid,
            obligations,
        )
    ]
    source_files = (
        sources
        + [Path(__file__)]
        + [
            public / file
            for file in ("train.json", "specification.json", "proposer_prompt.txt")
        ]
    )
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "simplest-adequate-scalar-repair-4",
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files
            },
            "versions": [
                fixed.platform.python_version(),
                np.__version__,
                scipy.__version__,
            ],
            "target": target,
            "units": units,
            "fit": ids[::2],
            "selection": selection,
            "confirmation": confirmation,
            "use_equal_history_bound": exact,
            "objective": (
                "all applicable selection features and "
                "equal-event mean NMSE on F and S <= limit"
            ),
            "fit_and_selection_nmse_limit": fixed.NMSE_LIMIT,
            "shape_policy": fixed.shapes.SHAPE_POLICY,
            "parent_budget": fixed.pilot.BUDGET,
            "candidate_max_nfev": 30,
            "candidate_start": (
                "scalar, product and lag each start from the same "
                "carrier fit and can retain that vector"
            ),
            "scalar_endpoints": "retain both carrier fit and equal-event refit",
            "strict_objective": "also pass every applicable fitting-event shape check",
            "edit_radius": radius,
            "extension_cost": EXTENSION_COST,
            "scalar_edits": "unit independent add/delete, free change of basis",
            "catalogue": (
                "any scalar B carrier including zero, optionally a centered "
                "product or a shared-initial driven lag"
            ),
            "public_obligations": public_roles,
        },
    )
    sig = plan["artifact_sha256"]

    def checkpoint(folder, name, compute):
        return fixed.pilot.checkpoint(root / folder, name, sig, compute)

    parent = checkpoint(
        "",
        "parent",
        lambda: fixed.scalar.search(
            fitting, target, units, allow_increments=False, **fixed.pilot.BUDGET
        )["models"][0],
    )
    parent_key = parent["id"]
    carriers, entries = catalogue(parent, names, units, radius)
    # Changing only coefficients costs zero. Retain the original vector as well.
    entries[parent_key + "|refit"] = dict(entries[parent_key])
    warm_keys = {parent_key}
    for key, item in list(entries.items()):
        if item["kind"] == "scalar" and item["carrier"] != parent_key:
            warm_key = key + "|warm"
            entries[warm_key] = dict(item)
            warm_keys.add(warm_key)
    costs = {k: item["cost"] for k, item in entries.items()}
    sealed_write(
        root / "catalogue.json", {"plan": sig, "carriers": carriers, "entries": entries}
    )
    reference = fixed._parent_scores(
        "selection", parent, [rows[e] for e in selection], target, scale
    )
    base_f = fixed._parent_scores("fitting", parent, fitting, target, scale)
    prepared_carriers, matched_scalars, evaluated_extensions = set(), set(), set()

    @cache
    def starting_fit(key):
        if key == parent_key:
            return {
                "model": parent,
                "fit_mean_event_nmse": fmean(v["nmse"] for v in base_f.values()),
            }
        record = carriers[key]
        if not record["terms"]:
            zero = {"id": key, "target": target, "terms": []}
            scores = [
                fixed.score_event("scalar", zero, r, target, scale) for r in fitting
            ]
            if any("error" in s for s in scores):
                return {"error": "Zero-drift forecast failed"}
            return {
                "model": zero,
                "fit_mean_event_nmse": fmean(s["nmse"] for s in scores),
            }
        prepared_carriers.add(key)
        return checkpoint(
            "starts",
            content_hash(key),
            lambda: fixed.fit_endpoint(
                {"kind": "scalar", "terms": record["terms"]}, fitting, target, scale
            ),
        )

    @cache
    def endpoint(key):
        entry = entries[key]
        base = starting_fit(entry["carrier"])
        if key in warm_keys:
            return base
        # A failure of the carrier alone cannot exclude its extension.
        start = base.get("model")
        if start is None:
            start = {
                "target": target,
                "terms": [
                    {**t, "coefficient": 0.0}
                    for t in carriers[entry["carrier"]]["terms"]
                ],
            }
        (matched_scalars if entry["kind"] == "scalar" else evaluated_extensions).add(
            key
        )

        def fit():
            try:
                model = extension.fit(
                    start,
                    fitting,
                    kind=entry["kind"],
                    drivers=tuple(entry["drivers"]),
                    max_nfev=30,
                )
                loss = fmean(
                    float(
                        np.mean(
                            (
                                (
                                    extension.forecast(
                                        model, **fixed.pilot.inputs(r, target)
                                    )
                                    - r["targets"][target]
                                )
                                / scale
                            )
                            ** 2
                        )
                    )
                    for r in fitting
                )
                if not np.isfinite(loss):
                    raise ValueError("Nonfinite fitted training loss")
                return {"model": model, "fit_mean_event_nmse": loss}
            except fixed.FIT_ERRORS as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}

        return checkpoint("fits", content_hash(key), fit)

    @cache
    def bound(supplied):
        return checkpoint(
            "bounds",
            content_hash(supplied),
            lambda: fixed.screening.prefit_bound(fitting, target, supplied),
        )

    def qualify(key):
        if (
            exact
            and bound(tuple(entries[key]["sources"]))["mean_event_nmse_lower_bound"]
            > fixed.NMSE_LIMIT
        ):
            return "prefit_proof"
        result = endpoint(key)
        if "error" in result:
            return "fit_failed"
        if result["fit_mean_event_nmse"] > fixed.NMSE_LIMIT:
            return "fitted_endpoint_over_limit"
        return None

    def evaluate(key, event):
        if key == parent_key and event in reference:
            return reference[event]

        def compute():
            model = endpoint(key)["model"]
            if entries[key]["kind"] == "scalar":
                return fixed.score_event("scalar", model, rows[event], target, scale)
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    forecast = extension.forecast(
                        model, **fixed.pilot.inputs(rows[event], target)
                    )
                    score = fixed.shapes.measure_shape(
                        rows[event]["time"],
                        rows[event]["targets"][target],
                        forecast,
                        scale,
                    )
                if not np.isfinite(score["nmse"]):
                    raise ValueError("Nonfinite selection loss")
                return {"features": score["features"], "nmse": score["nmse"]}
            except fixed.FIT_ERRORS as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}

        return checkpoint(Path("scores") / content_hash(key), event, compute)

    def structure(key):
        item = entries[key]
        return item["carrier"], item["kind"], tuple(item["drivers"])

    outcome = search.minimum_cost_repairs(
        costs, reference, evaluate, qualify=qualify, max_mean_nmse=fixed.NMSE_LIMIT
    )
    sealed_write(root / "decision.json", {"plan": sig, **outcome})
    search_work = {
        "scalar_warm_fits": len(prepared_carriers),
        "matched_scalar_fits": len(matched_scalars),
        "matched_extension_fits": len(evaluated_extensions),
        "parent_shortlist_separate": fixed.pilot.BUDGET["finalists"],
    }

    def misses_shape(score):
        return "error" in score or any(v is False for v in score["features"].values())

    def strict_qualify(key):
        reason = qualify(key)
        if reason is not None:
            return reason
        for event in base_f:
            if misses_shape(evaluate(key, event)):
                return "fitting_shape:" + event
        return None

    strict = search.minimum_cost_repairs(
        costs,
        reference,
        evaluate,
        qualify=strict_qualify,
        max_mean_nmse=fixed.NMSE_LIMIT,
    )
    sealed_write(root / "strict-decision.json", {"plan": sig, **strict})
    base_c = {e: evaluate(parent_key, e) for e in confirmation}
    panels = {parent_key: fixed.panel_summary(base_c, base_c)}
    repairs = {}
    for key in sorted(set(outcome["adequate"]) | set(strict["adequate"])):
        entry = entries[key]
        delta = edits.minimum_scalar_edits(
            terms(parent["terms"]), terms(carriers[entry["carrier"]]["terms"])
        )
        repairs[key] = {
            "scalar_edits": delta,
            "extra_law": entry["kind"],
            "drivers": entry["drivers"],
            "total_cost": entry["cost"],
            "fitted": endpoint(key),
            "fitting_shapes": fixed.panel_summary(
                {e: evaluate(key, e) for e in base_f}, base_f
            ),
            "selection": {e: evaluate(key, e) for e in selection},
        }
        panels[key] = fixed.panel_summary(
            {e: evaluate(key, e) for e in confirmation}, base_c
        )
    tiers = {}
    for key, row in outcome["candidates"].items():
        reason = row.get("reason", row["status"])
        tiers.setdefault(str(costs[key]), Counter())[reason] += 1
    summary = sealed_write(
        root / "summary.json",
        {
            "plan": sig,
            "parent": parent,
            "parent_fit_mean_nmse": fmean(v["nmse"] for v in base_f.values()),
            "parent_selection": reference,
            "parent_fitting_shapes": fixed.panel_summary(base_f, base_f),
            "registered_candidates": len(entries),
            "registered_structures": len({structure(k) for k in entries}),
            "minimum_structure_count": len({structure(k) for k in outcome["adequate"]}),
            "tiers": {k: dict(v) for k, v in tiers.items()},
            "forecast_decision": {
                k: v for k, v in outcome.items() if k != "candidates"
            },
            "strict_decision": {k: v for k, v in strict.items() if k != "candidates"},
            "search_work": search_work,
            "repairs": repairs,
            "confirmation": panels,
            "scientific_adequacy": obligations.mechanism_status(public_roles),
        },
    )
    if verify:
        # Score every admitted member independently of the search decision.
        adequate, admitted = [], 0
        for key in sorted(entries):
            if qualify(key) is not None:
                continue
            admitted += 1
            scores = [evaluate(key, e) for e in selection]
            if any(
                "error" in score or any(v is False for v in score["features"].values())
                for score in scores
            ):
                continue
            if sum((Fraction(score["nmse"]) for score in scores), Fraction()) <= len(
                scores
            ) * Fraction(fixed.NMSE_LIMIT):
                adequate.append(key)
        best = min((costs[k] for k in adequate), default=None)
        winners = sorted(k for k in adequate if costs[k] == best)
        if (
            winners != sorted(outcome["adequate"])
            or best != outcome["minimum_cost"]
            or not outcome["certified"]
        ):
            raise ValueError("Cheapest-first and exhaustive decisions differ")
        strict_adequate = [
            k
            for k in adequate
            if all(not misses_shape(evaluate(k, event)) for event in base_f)
        ]
        strict_cost = min((costs[k] for k in strict_adequate), default=None)
        if (
            not strict["certified"]
            or strict["minimum_cost"] != strict_cost
            or sorted(strict["adequate"])
            != sorted(k for k in strict_adequate if costs[k] == strict_cost)
        ):
            raise ValueError("Strict all-training-shapes decisions differ")
        sealed_write(
            root / "verification.json",
            {
                "plan": sig,
                "all_adequate": adequate,
                "all_strictly_adequate": strict_adequate,
                "adequate_with_matched_refits_only": [
                    k for k in adequate if k == parent_key or k not in warm_keys
                ],
                "minimum_cost": best,
                "minimum_repairs": winners,
                "selection_forecasts": admitted * len(selection),
                "qualification_evaluations": len(entries),
                "scalar_warm_fits": len(prepared_carriers),
                "matched_scalar_fits": len(matched_scalars),
                "matched_extension_fits": len(evaluated_extensions),
            },
        )
    return summary


def plot_forecasts(root: Path, public: Path, result: dict) -> None:
    """Render measured and predicted curves after the revision decision."""
    from scripts.plot_minimum_cost_repairs import render

    plan = sealed_read(root / "plan.json")
    rows = fixed.pilot.load_rows(public, "train")
    target = plan["target"]
    models = {"Parent": (fixed.scalar, result["parent"])}
    for i, (key, candidate) in enumerate(result["repairs"].items(), 1):
        if key != result["parent"]["id"]:
            module = fixed.scalar if candidate["extra_law"] == "scalar" else extension
            models[f"Repair {i}"] = (module, candidate["fitted"]["model"])
    panels = []
    for key in plan["confirmation"]:
        row = rows[key]
        panels.append(
            {
                "id": key,
                "time": row["time"],
                "observed": row["targets"][target],
                "predictions": {
                    name: mod.forecast(model, **fixed.pilot.inputs(row, target))
                    for name, (mod, model) in models.items()
                },
            }
        )
    render(root / "confirmation-forecasts.png", panels, target, plan["units"][target])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--public", type=Path, default=fixed.DEFAULT_PUBLIC)
    parser.add_argument("--max-cost", type=int, default=MAX_COST)
    parser.add_argument(
        "--plot", action="store_true", help="Plot training confirmation forecasts"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Score the entire registered catalogue as a control.",
    )
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(
            args.root, args.public, radius=args.max_cost, verify=args.verify
        )
        if args.plot:
            plot_forecasts(args.root, args.public, result)
    print(
        json.dumps(
            {"report": str(args.root / "summary.json"), **result["forecast_decision"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
