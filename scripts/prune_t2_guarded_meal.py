"""Delete centers from the trained meal response and test schedule transfer."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_compact_meal as trial
from scripts import t2_meal_curve_guard as guard

DEFAULT = trial.DEFAULT.parent / "t2-meal-incumbent-pruning-20261201"
local = guard.local


class CachedForecast:
    """Evaluate all nested subsets with shared coordinates and filtered kernels."""

    def __init__(self, endpoint, rows):
        self.rows = rows
        inputs = [trial.prior.seq.forecast_inputs(row) for row in rows]
        self.system, x, gate = local.coordinates(endpoint["reference"], inputs)
        f = self.system.forcing
        k = local.basis(
            x, gate, np.array(endpoint["centers"]), endpoint["scale"], endpoint["width"]
        )
        self.a = local._lag_basis(k, f.dt) * np.asarray(endpoint["alpha"])
        self.b = k * np.asarray(endpoint["beta"])
        self.base = local._base_i(self.system)
        self.gamma = np.zeros_like(self.base)
        if "meal_infusion_coefficients" in endpoint:
            self.gamma = guard._infusion_basis(f, gate) @ np.asarray(
                endpoint["meal_infusion_coefficients"]
            )

    def outputs(self, a, b):
        """Propagate the insulin correction into disposal before scoring."""
        sys = self.system
        f = sys.forcing
        ins = self.base * np.exp(np.clip(a + self.gamma, -3, 3))
        u = f.uii + np.maximum(local._disposal(sys, ins) + sys.disposal_scale * b, 0)
        return {
            k: v[:, :: f.substeps]
            for k, v in zip(guard.TARGETS, (sys.gp, ins, u), strict=True)
        }

    def prefix(self, ids):
        return self.outputs(
            self.a[..., ids].sum(axis=-1), self.b[..., ids].sum(axis=-1)
        )


def rank_centers(cache, fit_ids, var):
    """Rank by the normalized insulin/disposal MSE incurred by deleting one center."""
    if (
        len(set(fit_ids)) != len(fit_ids)
        or [r["trajectory_id"] for r in cache.rows] != (fit_ids)
        or any(not i.startswith("train_") for i in fit_ids)
    ):
        raise ValueError("Ranking requires exactly the named fitting events")
    a, b = cache.a.sum(axis=-1), cache.b.sum(axis=-1)
    truth = cache.outputs(a, b)
    impact = []
    for j in range(cache.a.shape[-1]):
        p = cache.outputs(a - cache.a[..., j], b - cache.b[..., j])
        diff = [
            np.mean((p[k][:, 1:] - truth[k][:, 1:]) ** 2) / var[k] for k in ("I", "U")
        ]
        impact.append(float(np.mean(diff)))
    order = sorted(range(len(impact)), key=lambda j: (-impact[j], j))
    return order, impact


def subset(endpoint, ids):
    """Serialize only the retained centers/weights and the optional infusion term."""
    if len(set(ids)) != len(ids) or any(
        j < 0 or j >= len(endpoint["alpha"]) for j in ids
    ):
        raise ValueError("Invalid subset of center indices")
    core = {k: endpoint[k] for k in ("reference", "scale", "width", "fit_ids", "size")}
    if "meal_infusion_coefficients" in endpoint:
        core["meal_infusion_coefficients"] = endpoint["meal_infusion_coefficients"]
    # 'size' is the allowed capacity in the existing decoder. len(centers)
    # determines the actual function. Keeping original order facilitates exact replay.
    for k in ("centers", "alpha", "beta"):
        core[k] = [endpoint[k][j] for j in sorted(ids)]
    return core


def predict(ep, row):
    """Evaluate a pruned endpoint, including when the group of centers is empty."""
    inputs = trial.prior.seq.forecast_inputs(row)
    if ep["centers"]:
        return guard.predict(ep, inputs)
    sys, _, gate = local.coordinates(ep["reference"], [inputs])
    f = sys.forcing
    r = np.zeros_like(f.meal)
    if "meal_infusion_coefficients" in ep:
        r = guard._infusion_basis(f, gate) @ np.asarray(
            ep["meal_infusion_coefficients"]
        )
    ins = local._base_i(sys) * np.exp(np.clip(r, -3, 3))
    u = f.uii + np.maximum(local._disposal(sys, ins), 0)
    return {
        k: arr[0, :: f.substeps]
        for k, arr in zip(guard.TARGETS, (sys.gp, ins, u), strict=True)
    }


def evaluate(cache, ids, var):
    result = cache.prefix(ids)
    return {
        row["trajectory_id"]: trial.measure(
            row, {k: v[j] for k, v in result.items()}, var
        )
        for j, row in enumerate(cache.rows)
    }


def features(events):
    """Enumerate measured shape checks passed by this endpoint."""
    return {
        f"{i}.{k}"
        for i, e in events.items()
        for k, passed in (e["checks"] | {"peak_list": e["all_prominent_peaks"]}).items()
        if passed
    }


def screen(name, source, rows, decision, fold):
    """Choose the smallest training-ranked prefix passing the frozen protections."""
    var = decision["variances"]
    fids, sids = (decision[k + "_ids"] for k in ("fit", "selection"))
    if set(fids) != set(source["fit_ids"]) or set(fids) != set(
        source["reference"]["parent"]["fit_ids"]
    ):
        raise ValueError("Pruning reference was fit on different events")
    fcache = CachedForecast(source, [rows[i] for i in fids])
    scache = fcache if fids == sids else CachedForecast(source, [rows[i] for i in sids])
    order, impact = rank_centers(fcache, fids, var)
    roles = {"fit": fcache, "selection": scache}
    base = {role: evaluate(cache, order, var) for role, cache in roles.items()}
    passed = {role: features(v) for role, v in base.items()}
    max_allowed = max(v["max_insulin_error"] for v in base["fit"].values())
    trace, accepted = [], []
    for k in range(len(order) + 1):
        entry = {"size": k}
        for role, cache in roles.items():
            if role == "selection" and scache is fcache:
                entry[role] = entry["fit"]
                continue
            ledger = evaluate(cache, order[:k], var)
            m = trial.aggregate(ledger)
            missed = sorted(passed[role] - features(ledger))
            parent = decision[role + "_metrics"]["parent"]["target_nmse"]
            worse = [
                t for t in guard.TARGETS if m["target_nmse"][t] > parent[t] + trial.TOL
            ]
            entry[role] = {
                "lost_checks": missed,
                "worse_than_parent": worse,
                "max_insulin_error": m["max_insulin_error"],
                "nmse": m["nmse"],
                "target_nmse": m["target_nmse"],
                "complete_meals": len(m["complete_with_peaks"]),
                "meal_events": m["meal_events"],
            }
        entry["qualified"] = (
            all(
                not entry[r]["lost_checks"] and not entry[r]["worse_than_parent"]
                for r in roles
            )
            and entry["fit"]["max_insulin_error"] <= max_allowed + guard.ERROR_TOL
            and (
                fold != "full"
                or entry["fit"]["complete_meals"] == entry["fit"]["meal_events"]
            )
        )
        if entry["qualified"]:
            accepted.append(k)
        trace.append(entry)
    winner = min(accepted) if accepted else len(order)
    ep = subset(source, order[:winner])
    # Replay the serialized selection through the normal one-event decoder.
    for cache in roles.values():
        direct = cache.prefix(order[:winner])
        for j, row in enumerate(cache.rows):
            actual = predict(ep, row)
            for t in guard.TARGETS:
                np.testing.assert_allclose(
                    actual[t], direct[t][j], rtol=1e-9, atol=1e-8
                )
    return {
        "source": name,
        "fold": fold,
        "status": "qualified" if accepted else "fallback_to_incumbent",
        "source_size": len(order),
        "fit_cap": max_allowed,
        "selected": winner,
        "retained_indices": sorted(order[:winner]),
        "rank": order,
        "individual_impacts": impact,
        "accepted_sizes": accepted,
        "endpoint": ep,
        "trace": trace,
    }


def run(dest: Path) -> dict:
    """Freeze every prefix choice before opening the omitted training curves."""
    rows = trial.prior.base.load_rows()
    oldplan, locks = (
        sealed_read(trial.DEFAULT / n) for n in ("plan.json", "choices.json")
    )
    if (
        content_sha256(rows) != oldplan["training"]
        or oldplan["artifact_sha256"] != locks["plan"]
    ):
        raise ValueError("Training source changed")
    plan = sealed_write(
        dest / "plan.json",
        {
            "source": locks["artifact_sha256"],
            "training": oldplan["training"],
            "code": trial.prior.seq.metrics.prior._hash(Path(__file__)),
            "panels": oldplan["panels"],
            "ranking": (
                "Fit-only change in normalized I and U predictions on deleting one "
                "center. Rank descending by mean squared change, then ascending "
                "center index."
            ),
            "subsets": (
                "All nested prefixes from zero centers to the entire fitted "
                "dictionary. Keep center coordinates, scale, width, infusion term "
                "and remaining weights fixed."
            ),
            "acceptance": (
                "Preserve every incumbent matched meal feature and whole peak list "
                "on fit and selection, and target scores relative to parent on "
                "both. Require fitting max insulin error at most incumbent. "
                "Additional full-fit requirement is complete meal coverage. "
                "Smallest passing prefix wins, otherwise keep incumbent."
            ),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    record, models = {}, {}
    for fold in plan["panels"]:
        decision = trial.previous.previous.older(
            trial.DEFAULT / "decisions" / f"{fold}.json", locks["folds"][fold]
        )
        raw = trial.previous.previous.older(
            trial.previous.DEFAULT / "fits" / fold / "guarded96.json",
            decision["identity"]["guarded96"],
        )
        rec = trial.prior.cached(
            dest / "decisions" / f"{fold}.json",
            {
                "source": raw["artifact_sha256"],
                "decision": decision["artifact_sha256"],
                "plan": plan["artifact_sha256"],
            },
            lambda fold=fold, raw=raw, decision=decision: screen(
                raw["artifact_sha256"], raw["value"], rows, decision, fold
            ),
        )
        record[fold] = rec["artifact_sha256"]
        models[fold] = rec["value"]
    lock = sealed_write(
        dest / "choices.json", {"plan": plan["artifact_sha256"], "folds": record}
    )
    source_summary = sealed_read(trial.DEFAULT / "summary.json")
    if source_summary["decisions"] != locks["artifact_sha256"]:
        raise ValueError("Archived curves come from different fold choices")
    results = {}
    for role in ("full", "assessment"):
        events = {}
        for i, h in source_summary["curves"][role].items():
            old = trial.previous.previous.older(
                trial.DEFAULT / "curves" / role / f"{i}.json", h
            )
            fold = old["fold"]
            if i not in plan["panels"][fold]["assessment_ids"]:
                raise ValueError("Wrong assessment fold")
            pred = predict(models[fold]["endpoint"], rows[i])
            curve = sealed_write(
                dest / "curves" / role / f"{i}.json",
                {
                    "prior": h,
                    "choices": lock["artifact_sha256"],
                    "event": i,
                    "fold": fold,
                    "predictions": {t: v.tolist() for t, v in pred.items()},
                },
            )
            events[i] = trial.measure(rows[i], curve["predictions"], old["variances"])
        meal_only = {
            i: e
            for i, e in events.items()
            if e["meal_count"]
            and not np.any(rows[i]["inputs"][trial.prior.base.INFUSION])
        }
        results[role] = {
            "metrics": trial.aggregate(events),
            "events": events,
            "meal_only": trial.aggregate(meal_only),
        }
    return sealed_write(
        dest / "summary.json",
        {
            "decisions": lock["artifact_sha256"],
            "plan": plan["artifact_sha256"],
            "folds": {
                f: {
                    k: v[k]
                    for k in (
                        "source_size",
                        "selected",
                        "accepted_sizes",
                        "status",
                        "fit_cap",
                    )
                }
                for f, v in models.items()
            },
            **results,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    args = cli.parse_args()
    with _lock(args.output):
        result = run(args.output)
    print(result["folds"])
