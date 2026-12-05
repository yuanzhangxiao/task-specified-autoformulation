"""Construct scalar parents for the memory policy from two public training panels."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_minimum_cost_repairs as primary

fixed = primary.fixed


def select_parents(
    root: Path,
    sig: str,
    fitting: list[dict],
    selection: list[dict],
    target: str,
    units: dict,
    *,
    radius: int,
    use_prefit: bool,
) -> dict:
    """Return the original and every cheapest scalar endpoint passing F and S.

    Use the initial-fit and refitted vectors, solver limits, exact pre-fit check
    (if authorized by the public contract) and separate F/S fidelity thresholds
    from the minimum-cost rehearsal. Nothing in this entry point reads a
    previous campaign or takes confirmation samples. The caller's sealed
    signature records code, environment and experiment policy.
    """
    if not fitting or not selection or type(radius) is not int or radius < 0:
        raise ValueError(
            "Two nonempty training panels and a nonnegative edit radius are required"
        )
    if type(use_prefit) is not bool or not isinstance(sig, str) or not sig:
        raise ValueError(
            "Require a sealed experiment identity and boolean pre-fit policy"
        )
    all_rows = fitting + selection
    ids = [r["id"] for r in all_rows]
    if any(
        not isinstance(k, str) or not k.startswith("train_") or len(k) < 7 for k in ids
    ):
        raise ValueError("Parent selection accepts only train_* events")
    if len(set(ids)) != len(ids):
        raise ValueError("Parent selection needs distinct, disjoint training events")
    names = sorted(fitting[0]["supplied"])
    if set(units) != {target, *names} or target in names:
        raise ValueError(
            "Expected separate supplied and target variables with public units"
        )
    if any(
        set(r["supplied"]) != set(names) or set(r["targets"]) != {target}
        for r in all_rows
    ):
        raise ValueError("Inconsistent scalar event inventories")
    fitting = sorted(fitting, key=lambda r: r["id"])
    selection = sorted(selection, key=lambda r: r["id"])
    rows = {r["id"]: r for r in selection}
    scale = float(np.std(np.concatenate([r["targets"][target] for r in fitting])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The pooled fitting target must have finite positive variance")

    def panel_digest(panel):
        return content_hash(
            [
                {
                    "id": r["id"],
                    "time": np.asarray(r["time"], dtype=float).tolist(),
                    "target": np.asarray(r["targets"][target], dtype=float).tolist(),
                    "supplied": {
                        k: np.asarray(r["supplied"][k], dtype=float).tolist()
                        for k in names
                    },
                }
                for r in panel
            ]
        )

    directory = root / "scalar-parents"
    plan = sealed_write(
        directory / "plan.json",
        {
            "protocol": "cold-scalar-parent-search-1",
            "upstream": sig,
            "target": target,
            "units": units,
            "fit": panel_digest(fitting),
            "selection": panel_digest(selection),
            "radius": radius,
            "use_prefit": use_prefit,
            "shortlist": fixed.pilot.BUDGET,
            "refit_nfev": 30,
            "panel_nmse_limit": fixed.NMSE_LIMIT,
            "feature_policy": fixed.shapes.SHAPE_POLICY,
        },
    )

    def receipt(folder, key, compute):
        return fixed.pilot.checkpoint(
            directory / folder, content_hash(key), plan["artifact_sha256"], compute
        )

    def initial_search():
        result = fixed.scalar.search(
            fitting, target, units, allow_increments=False, **fixed.pilot.BUDGET
        )
        return {"model": result["models"][0], "fits": len(result["models"])}

    initial = receipt("initial", target, initial_search)
    original = initial["model"]
    original_id = original["id"]
    carriers, expanded = primary.catalogue(original, names, units, radius)
    entries = {}
    warm_keys = set()
    for name in carriers:
        initial_key = name if name == original_id else name + "|warm"
        refit_key = name + "|refit" if name == original_id else name
        entries[initial_key] = entries[refit_key] = expanded[name]
        warm_keys.add(initial_key)
    base_s = fixed._parent_scores("selection", original, selection, target, scale)
    base_f = fixed._parent_scores("fitting", original, fitting, target, scale)

    def training_loss(model, forecast):
        values = []
        for r in fitting:
            pred = forecast(model, **fixed.pilot.inputs(r, target))
            values.append(float(np.mean(((pred - r["targets"][target]) / scale) ** 2)))
        loss = fmean(values)
        if not np.isfinite(loss):
            raise ValueError("Nonfinite scalar training loss")
        return loss

    warm_fits, refits = set(), set()

    @cache
    def warm(key):
        if key == original_id:
            return {
                "model": original,
                "fit_mean_event_nmse": fmean(x["nmse"] for x in base_f.values()),
            }
        spec = carriers[key]["terms"]
        if not spec:
            model = {"id": key, "target": target, "terms": []}
            return {
                "model": model,
                "fit_mean_event_nmse": training_loss(model, fixed.scalar.forecast),
            }
        warm_fits.add(key)
        return receipt(
            "starts",
            key,
            lambda: fixed.fit_endpoint(
                {"kind": "scalar", "terms": spec}, fitting, target, scale
            ),
        )

    @cache
    def endpoint(key):
        carrier = entries[key]["carrier"]
        start = warm(carrier)
        if key in warm_keys:
            return start

        def refit():
            model = start.get(
                "model",
                {
                    "target": target,
                    "terms": [
                        t | {"coefficient": 0.0} for t in carriers[carrier]["terms"]
                    ],
                },
            )
            try:
                new = primary.extension.fit(
                    model, fitting, kind="scalar", drivers=(), max_nfev=30
                )
                return {
                    "model": new,
                    "fit_mean_event_nmse": training_loss(
                        new, primary.extension.forecast
                    ),
                }
            except fixed.FIT_ERRORS as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}

        refits.add(key)
        return receipt("fits", key, refit)

    @cache
    def bound(sources):
        return receipt(
            "bounds",
            sources,
            lambda: fixed.screening.prefit_bound(fitting, target, sources),
        )

    def qualify(key):
        if (
            use_prefit
            and bound(tuple(entries[key]["sources"]))["mean_event_nmse_lower_bound"]
            > fixed.NMSE_LIMIT
        ):
            return "prefit_proof"
        fitted = endpoint(key)
        if "error" in fitted:
            return "fit_failed"
        if fitted["fit_mean_event_nmse"] > fixed.NMSE_LIMIT:
            return "fitted_endpoint_over_limit"
        return None

    def score(key, event):
        if key == original_id:
            return base_s[event]
        return receipt(
            "scores",
            [key, event],
            lambda: fixed.score_event(
                "scalar", endpoint(key)["model"], rows[event], target, scale
            ),
        )

    decision = primary.search.minimum_cost_repairs(
        {k: e["cost"] for k, e in entries.items()},
        base_s,
        score,
        qualify=qualify,
        max_mean_nmse=fixed.NMSE_LIMIT,
    )
    models = {original_id: original} | {
        key: endpoint(key)["model"] for key in decision["adequate"]
    }
    return sealed_write(
        directory / "selection.json",
        {
            "plan": plan["artifact_sha256"],
            "original_id": original_id,
            "original": original,
            "decision": decision,
            "entries": entries,
            "models": models,
            "work": {
                "structures": len(carriers),
                "registered_endpoints": len(entries),
                "initial_shortlist_fits": initial["fits"],
                "other_warm_fits": len(warm_fits),
                "matched_refits": len(refits),
                "selection_evaluations": decision["evaluations"],
            },
        },
    )
