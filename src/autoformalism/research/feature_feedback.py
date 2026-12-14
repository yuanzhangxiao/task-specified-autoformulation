"""Deterministic, training-only hypotheses for an isolated T2 peak discrepancy."""

from __future__ import annotations

import numpy as np

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.peak_recovery_probe import OFFSETS
from autoformalism.research.recovery_peak_timing import TOLERANCE_MIN

MIN_GAIN = 0.05  # exploratory relative margin for both the aggregate and largest dose


def _improves(candidate: dict, baseline: dict) -> bool:
    a = np.asarray(candidate["by_dose_rmse"])
    b = np.asarray(baseline["by_dose_rmse"])
    return bool(
        candidate["rmse"] + 1e-8 <= (1 - MIN_GAIN) * baseline["rmse"]
        and a[-1] + 1e-8 <= (1 - MIN_GAIN) * b[-1]
        and np.all(a[:-1] <= b[:-1] + 1e-8)
    )


def _score(design: np.ndarray, response: np.ndarray) -> dict | None:
    """Omit each dose from the small proxy solve. The parent fit stays fixed."""
    errors = []
    for i in range(len(design)):
        mask = np.arange(len(design)) != i
        train = design[mask].reshape(-1, design.shape[-1])
        coef, _, rank, _ = np.linalg.lstsq(train, response[mask].ravel(), rcond=1e-8)
        if rank != train.shape[1]:
            return None
        errors.append(float(np.mean((design[i] @ coef - response[i]) ** 2)))
    if not np.isfinite(errors).all():
        return None
    return {
        "rmse": float(np.sqrt(np.mean(errors))),
        "by_dose_rmse": np.sqrt(errors).tolist(),
    }


def _catalog(inputs, prior, timing, groups) -> tuple[list, dict | None]:
    """Screen the single-square grammar of discovery_systems._rank.

    Approximate changes around each observed peak using changes in driving
    terms along the parent's simulated trajectories. This surrogate excludes
    feedback from the proposed edit and cannot qualify the edited ODE.
    """
    contract, item, rows = inputs
    spec, fit = item["spec"], prior["fit"]
    target = item["target"]
    inventory = spec["evidence"].get("screen_by_target", {}).get(target)
    if not inventory or any(p["target"] == target for p in contract["required_paths"]):
        return [], None
    terms = inventory["terms"]
    names = [n for n in terms if not n.endswith("^2")]
    squares = [n[:-2] for n in terms if n.endswith("^2")]
    if (
        len(squares) > 1
        or not names
        or not set(squares) <= set(names)
        or not set(names) <= set(spec["graph"]["sources"][target])
    ):
        return [], None
    existing = next(iter(squares), None)
    samples = solver._rows(rows, "train")
    model = solver._Rollout(
        spec["graph"],
        spec["formula"],
        sorted(fit["scales"]),
        solver.replay_grid(fit["rk4_substeps"])[1],
    )
    values = model.run(
        [model.record(r) for r in samples],
        [fit["parameters"][n] for n in model.parameters],
    )
    blocks = {}
    for row, (_, states) in zip(samples, values, strict=True):
        event = timing["events"][row.trajectory_id]
        if event["group_id"] is None:
            continue
        grid = event["observed_time"] + np.asarray([0, *OFFSETS])
        loc = np.searchsorted(row.time, grid)
        if (
            max(loc) >= len(row.time)
            or min(grid) < event["meal_onset_min"]
            or not np.array_equal(np.asarray(row.time)[loc], grid)
        ):
            return [], None
        drivers = (
            row.inputs | row.auxiliaries | dict(zip(model.states, states, strict=True))
        )
        if not set(names) <= drivers.keys():
            return [], None
        blocks[row.trajectory_id] = np.array(
            [row.targets[target], *[drivers[n] for n in names]]
        )[:, loc]
    # Equal weight per dose. Dividing all source windows by common scales
    # only changes coordinates because each square has its linear term.
    raw = np.stack(list(blocks.values()))
    center, scale = raw.mean(axis=(0, 2)), raw.std(axis=(0, 2))
    if min(scale) <= 1e-10:
        return [], None
    windows = {}
    for key, block in blocks.items():
        x = ((block - center[:, None]) / scale[:, None])[1:]
        z = np.vstack((block[0], x, x**2))
        windows[key] = (z[:, 1:] - z[:, :1]).T
    data = np.stack(
        [
            np.mean([windows[key] for key in timing["groups"][g]["events"]], axis=0)
            for g in groups
        ]
    )
    scores = []
    for j, source in enumerate([None, *names]):
        cols = list(range(1, len(names) + 1))
        if source is not None:
            cols.append(len(names) + j)
        result = _score(data[:, :, cols], data[:, :, 0])
        if result:
            scores.append({"square": source, **result})
    reference = [s for s in scores if s["square"] in (None, existing)]
    if len(reference) != 1 + len(squares):
        return scores, None
    # Every smaller dose is protected against both the affine and current forms.
    eligible = [
        s
        for s in scores
        if s["square"] not in (None, existing)
        and all(_improves(s, r) for r in reference)
    ]
    if not eligible:
        return scores, None
    best = min(eligible, key=lambda s: s["rmse"])
    return scores, {
        "family": "quadratic",
        "source": best["square"],
        "target": target,
        "replace": existing,
    }


def feedback(inputs: tuple, prior: dict, evidence: dict) -> dict:
    """Route only resolved, reproducible discrepancies to exploratory construction."""
    _, item, rows = inputs
    ids = [r["trajectory_id"] for r in rows]
    if ids != prior["fit_ids"] or not all(k.startswith("train_") for k in ids):
        raise ValueError("Expected the original fitting subset")
    result = {
        "action": "abstain",
        "text": "Insufficient fitting evidence.",
        "proposal": None,
    }
    if evidence["status"] == "repaired":
        return result | {
            "action": "retain",
            "text": "The existing equations passed the feature refit.",
        }
    if (
        evidence["status"] != "tradeoff"
        or not prior["feedback"]["stable"]
        or len(prior["branches"]) != 2
        or item["target"] != "I"
    ):
        return result
    first, second = [b["timing"] for b in prior["branches"]]
    if not first or not second or first["groups"].keys() != second["groups"].keys():
        return result
    groups = sorted(first["groups"], key=lambda k: float(k.removesuffix("g")))
    if len(groups) < 3:
        return result
    observations = []
    for g in groups:
        events = first["groups"][g]["events"]
        if (
            not events
            or events != second["groups"][g]["events"]
            or not set(events) <= set(ids)
        ):
            return result
        errors = [
            t["events"][k]["error_minutes"] for t in (first, second) for k in events
        ]
        if any(x is None or not np.isfinite(x) for x in errors):
            return result
        if g == groups[-1]:
            if max(errors) >= -TOLERANCE_MIN:
                return result
        elif max(map(abs, errors)) > TOLERANCE_MIN:
            return result
        observations.append(
            {"grams": float(g[:-1]), "events": events, "error_minutes": errors}
        )
    last = observations[-1]
    timed_ids = [k for obs in observations for k in obs["events"]]
    qualified = [
        t
        for t in evidence["trials"]
        if t["qualified"]
        and t["settled"]
        and t["timing"]
        and set(timed_ids) <= t["timing"].keys()
        and set(t["regressions"]) <= set(ids)
        and all(
            t["timing"].get(k) is not None and np.isfinite(t["timing"][k])
            for k in last["events"]
        )
    ]
    if not qualified:
        return result
    alternatives = []
    for trial in qualified:
        errors = trial["timing"]
        disrupted = [
            k
            for k in timed_ids
            if k not in last["events"]
            and (
                errors[k] is None
                or not np.isfinite(errors[k])
                or abs(errors[k]) > TOLERANCE_MIN
            )
        ]
        alternatives.append(
            {
                "source": trial["source"],
                "error_min": max(abs(errors[k]) for k in last["events"]),
                "within_budget": trial["within_budget"],
                "regressions": trial["regressions"],
                "smaller_peaks_lost": disrupted,
                "nmse": trial["nmse"],
            }
        )
    best = min(
        alternatives,
        key=lambda x: (
            x["error_min"],
            not x["within_budget"],
            len(x["smaller_peaks_lost"]),
            len(x["regressions"]),
            x["source"],
        ),
    )
    closest = best["error_min"]
    if any(
        x["error_min"] <= TOLERANCE_MIN
        and x["within_budget"]
        and not x["smaller_peaks_lost"]
        for x in alternatives
    ):
        # A possible joint repair needs independent confirmation first.
        return result
    result["observations"] = observations
    result["qualified_trials"] = len(qualified)
    try:
        scores, proposal = _catalog(inputs, prior, first, groups)
    except (ArithmeticError, np.linalg.LinAlgError):
        return result
    result.update(
        proxy=scores,
        proposal=proposal,
        dose_order=groups,
        minimum_relative_gain=MIN_GAIN,
        screen_scope=(
            "Conditional training screen. Parent fitted on all fitting rows. "
            "Only proxy slopes are re-estimated leaving one dose out. "
            "No independent forecast or causal conclusion."
        ),
    )
    result["best_timing_trial"] = best
    result["closest_qualified_peak_error_min"] = closest
    current = max(abs(x) for x in last["error_minutes"])
    text = (
        f"Both starts peak early by up to {current:g} minutes at "
        f"{last['grams']:g} g. All {len(groups) - 1} smaller meal sizes are within "
        f"{TOLERANCE_MIN:g} minutes. The best timing error among qualified "
        f"refits is {closest:g} minutes ({best['source']}). "
    )
    if not best["within_budget"]:
        text += f"Event error budgets exceeded on {', '.join(best['regressions'])}. "
    if best["smaller_peaks_lost"]:
        text += f"Peak timing lost on {', '.join(best['smaller_peaks_lost'])}. "
    text += (
        "No joint correction was verified. A change shared across doses may "
        "disturb the smaller responses. Test whether curvature lets the response "
        "vary with the drive level. "
    )
    if proposal:
        result["action"] = "test_catalog_candidate"
        text += (
            f"Conditional training screening favors a square of the standardized "
            f"{proposal['source']} term in the {proposal['target']} drive. "
        )
    else:
        result["action"] = "request_hypothesis"
        text += "No new square qualified. Propose a shared causal alternative. "
    result["text"] = text + (
        "Preserve the smaller meals and matched input response. Require full refitting "
        "and per-event replay before replacing the parent."
    )
    return result
