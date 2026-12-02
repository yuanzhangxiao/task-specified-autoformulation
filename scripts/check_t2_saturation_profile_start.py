"""Continue the nominated saturation from its fitting-event profile optimum."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_saturating_meal as study

engine = study.engine
prev = engine.previous


def profile_starts(parent: dict, rows: list[dict], nomination: dict) -> dict:
    """Choose nested linear and nonlinear starts by mean MSE on all fitting events."""
    choice = nomination["decision"]
    if choice not in study.adapter.PARAMETERS or sorted(
        r["trajectory_id"] for r in rows
    ) != sorted(parent["fit_ids"]):
        raise ValueError("Require a nominated edit and the parent's fitting rows")
    parameter = study.adapter.PARAMETERS[choice]
    term = nomination["terms"][choice]
    bgrid, gains = term["curvature_grid"], term["gain_grid"]
    n = parent["reference"]["substeps"]
    f, gp = prev._glucose(parent, rows, "simulated", n)
    drives = engine.Drives.prepare(parent, f, gp)
    target = np.stack([r["targets"]["I"] for r in rows])[:, 1:]
    costs = np.empty((len(bgrid), len(gains)))
    for j, b in enumerate(bgrid):
        for k, a in enumerate(gains):
            ep = parent | {"parameters": parent["parameters"] | {parameter: a}}
            y = drives.insulin(ep, f, choice, b)[:, n::n]
            costs[j, k] = np.mean((y - target) ** 2)
    ib, ia = np.unravel_index(np.argmin(costs), costs.shape)
    out = {}
    for arm, j, k in (("linear", 0, int(np.argmin(costs[0]))), (choice, ib, ia)):
        out[arm] = {
            "parameter": parameter,
            "gain": gains[k],
            "curvature": bgrid[j],
            "profile_mse": float(costs[j, k]),
        }
    return out


def continue_fit(
    parent: dict, rows: list[dict], arm: str, start: dict, budget: int
) -> dict:
    """Minimize the identical full feature objective from the MSE-selected start."""
    ids = [r["trajectory_id"] for r in rows]
    if (
        budget < 2
        or len(ids) != len(set(ids))
        or set(ids) != set(parent["fit_ids"])
        or set(ids) != set(parent["reference"]["fit_ids"])
        or any(not k.startswith("train_") for k in ids)
    ):
        raise ValueError(
            "Require the original fitting cohort and budget for both starts"
        )
    engine._shape(arm, start["curvature"])
    p = parent["parameters"]
    ref = parent["reference"]
    f, gp = prev._glucose(parent, rows, "simulated", ref["substeps"])
    drives = engine.Drives.prepare(parent, f, gp)
    evidence = prev.InsulinEvidence.from_fit(rows, ref)
    keys = [
        k for k in prev.INSULIN_PARAMETERS if k != "i_infusion" or np.any(f.infusion)
    ]
    spec = prev.model.base.parameter_spec("secretion")
    bounds = [spec[k][1:] for k in keys]
    if arm != "linear":
        bounds.append((0.0, engine.B_MAX))
        keys.append("curvature")
    archived = p | {"curvature": 0.0}
    initial = archived | {
        start["parameter"]: start["gain"],
        "curvature": start["curvature"],
    }
    x0 = np.array([initial[k] for k in keys])
    xa = np.array([archived[k] for k in keys])
    calls = 0
    best = np.inf
    winner = xa.copy()

    def endpoint(x):
        values = dict(zip(keys, x.tolist(), strict=True))
        b = values.pop("curvature", 0.0)
        return parent | {"parameters": p | values, "curvature": b, "shape_arm": arm}

    def residual(x):
        nonlocal calls, best, winner
        if calls >= budget:
            raise engine.ode._Ceiling
        calls += 1
        ep = endpoint(x)
        insulin = drives.insulin(ep, f, arm, ep["curvature"])[:, :: f.substeps]
        r = evidence.residuals(insulin)
        objective = float(r @ r)
        if not np.isfinite(objective):
            raise ValueError("Nonfinite continuation objective")
        if objective < best:
            best, winner = objective, x.copy()
        return r

    residual(xa)
    original = best
    first = residual(x0)
    status = "evaluation_limit"
    solver_terminal = None
    try:
        opt = least_squares(
            residual, x0, bounds=np.array(bounds).T, max_nfev=budget, method="trf"
        )
        status = "converged" if opt.success else "evaluation_limit"
        solver_terminal = {
            "curvature": endpoint(opt.x)["curvature"],
            "objective": float(2 * opt.cost),
        }
    except engine.ode._Ceiling:
        pass

    def components(x: np.ndarray) -> dict:
        point = endpoint(x)
        insulin = drives.insulin(point, f, arm, point["curvature"])[:, :: f.substeps]
        y = evidence.observed.copy()
        y[..., 1] = insulin
        normalized = (
            y[:, 1:, 1] - evidence.observed[:, 1:, 1]
        ) / evidence.insulin_scale
        parts = {"insulin_trajectory": float(np.mean(normalized**2))}

        def total(vectors):
            return float(sum(np.sum(v**2) for v in vectors))

        if evidence.features is not None:
            timing, features = evidence.features.residuals(y, evidence.insulin_scale)
            parts.update(
                peak_time_and_lag=total([timing]), meal_levels=total([features])
            )
        parts["peak_order"] = total(
            prev.model.prior.peak.order_residuals(evidence.contrasts, y)
        )
        if evidence.first is not None:
            parts["first_rise"] = total([evidence.first.residuals(y)])
        if evidence.phases is not None:
            parts["rise_profile"] = total([evidence.phases.residuals(y)])
        parts["timing_and_fasting"] = total(evidence.timing.residuals(y))
        full = evidence.residuals(insulin)
        if not np.isclose(sum(parts.values()), full @ full):
            raise ValueError("Loss decomposition did not reproduce fitting objective")
        return parts

    return {
        "solver_terminal": solver_terminal,
        "loss_components": {
            k: components(x)
            for k, x in (("parent", xa), ("start", x0), ("fit", winner))
        },
        "start": endpoint(x0),
        "original_objective": original,
        "start_objective": float(first @ first),
        "fit": endpoint(winner),
        "objective": best,
        "status": status,
        "nfev": calls,
        "free": keys,
        "budget": budget,
    }


def scores(ep: dict, rows: dict, ids: list[str], var: dict, reference: dict) -> dict:
    metrics, details = {}, {}
    for i in ids:
        _, metrics[i], _, details[i] = study.score(ep, rows[i], var)
    return study.selection_scores(metrics, details, rows, reference)


def run(root: Path) -> dict:
    """Audit the frozen fitting and selection cohorts."""
    plan, choices = (sealed_read(root / f"{s}.json") for s in ("plan", "choices"))
    rows = study.prior.old.prior.primary.prior.base.load_rows()
    if (
        plan["artifact_sha256"] != choices["plan"]
        or plan["protocol"] != study.PROTOCOL
        or study.make_plan(
            study.SOURCE, study.REFERENCE, rows, plan["budget_per_start"]
        )
        != {k: v for k, v in plan.items() if k != "artifact_sha256"}
    ):
        raise ValueError("Archived study plan changed")
    identity = {
        "plan": plan["artifact_sha256"],
        "choices": choices["artifact_sha256"],
        "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    trials = {}
    for fold, signature in choices["decisions"].items():
        decision = sealed_read(root / "decisions" / f"{fold}.json")
        if (
            decision["artifact_sha256"] != signature
            or decision["plan"] != identity["plan"]
        ):
            raise ValueError("Frozen decision changed")
        if decision["nomination"] == "retain_linear":
            continue
        nomination = sealed_read(root / "nominations" / f"{fold}.json")
        if nomination["artifact_sha256"] != decision["nomination_receipt"]:
            raise ValueError("Nomination changed")
        _, models = study.prior.selection_models(study.SOURCE, fold, plan)
        ep = models["simulated_parent"]
        baseline = sealed_read(study.REFERENCE / "decisions" / f"{fold}.json")
        if baseline["artifact_sha256"] != plan["reference_decisions"][fold]:
            raise ValueError("Acceptance reference changed")
        reference = baseline["selection"][study.prior.old.prior.primary.OLD]
        fit_rows = [rows[i] for i in decision["fit_ids"]]
        starts = profile_starts(ep, fit_rows, nomination["value"])
        trials[fold] = {}
        for arm, start in starts.items():
            rec = study.prior.old.cached(
                root / "profile-starts" / f"{fold}-{arm}.json",
                identity | {"fold": fold, "arm": arm, "start": start},
                partial(
                    continue_fit, ep, fit_rows, arm, start, plan["budget_per_start"]
                ),
            )["value"]
            trials[fold][arm] = {
                "profile": start,
                "solver_terminal": rec["solver_terminal"],
                "loss_components": rec["loss_components"],
                "original_objective": rec["original_objective"],
                "start_objective": rec["start_objective"],
                "objective": rec["objective"],
                "curvature": rec["fit"]["curvature"],
                "nfev": rec["nfev"],
                "status": rec["status"],
                "budget": rec["budget"],
                "previous_winner": decision["trials"][arm][decision["winners"][arm]],
                "selection": {
                    point: scores(
                        rec[point],
                        rows,
                        decision["selection_ids"],
                        decision["variances"],
                        reference,
                    )
                    for point in ("start", "fit")
                },
            }
    return sealed_write(
        root / "profile-starts.json",
        identity
        | {
            "protocol": "diagnostic-mse-profile-start-v1",
            "trials": trials,
            "used_for_main_decisions": False,
            "omitted_events_scored": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.DEFAULT)
    print(run(parser.parse_args().root)["artifact_sha256"])
