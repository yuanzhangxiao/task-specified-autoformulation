"""Train-only comparison of finite equation families and shape revisions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import scipy

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import (
    affine_direction_certificate,
    ordered_driver_certificate,
)
from autoformalism.research import finite_revision_search as selector
from autoformalism.research import nonlinear_input_family as nonlinear
from autoformalism.research import public_latent_equations as latent
from autoformalism.research import public_signal_equations as scalar
from autoformalism.research import scalar_family_screen as screening
from autoformalism.research import trajectory_shape_revision as shapes
from autoformalism.staged_topology import content_hash
from scripts import run_public_cstr_discovery as pilot

DEFAULT_PUBLIC = pilot.PUBLIC.with_name(pilot.PUBLIC.name.replace("_easy_", "_hard_"))
DEFAULT_ROOT = Path("output/finite-shape-revision-training-v2")
NMSE_LIMIT = 0.10
TIERS = ("A4", "B4", "B_all", "B_all_lag2", "B_all_lag3", "B_all_lag3_product")
FIT_ERRORS = (ArithmeticError, ValueError, np.linalg.LinAlgError)


def roster(target: str, names: list[str], units: dict) -> tuple[dict, dict]:
    """Keep candidate provenance and the nested comparison tiers before scoring."""
    entries, counts = {}, {}
    for label, changes, cap in (
        ("A4", False, 4),
        ("A_all", False, None),
        ("B4", True, 4),
        ("B_all", True, None),
    ):
        supports, counts[label] = screening.enumerate_supports(
            target, names, units, allow_increments=changes, max_terms=cap
        )
        for terms in supports:
            key = "+".join(f"{t.kind}({','.join(t.channels)})" for t in terms)
            if key not in entries:
                entries[key] = {
                    "kind": "scalar",
                    "terms": [
                        {"kind": t.kind, "channels": list(t.channels)} for t in terms
                    ],
                    "sources": sorted(
                        {n for t in terms for n in t.channels} - {target}
                    ),
                    "labels": [],
                }
            entries[key]["labels"].append(label)
    for drivers in latent.families(names, max_latents=3):
        key = "lag:" + ",".join(drivers)
        entries[key] = {
            "kind": "lag",
            "drivers": list(drivers),
            "sources": names,
            "labels": ["lag3"] + (["lag2"] if len(drivers) <= 2 else []),
        }
    for drivers in nonlinear.families(names):
        key = "product:" + ",".join(drivers)
        entries[key] = {
            "kind": "product",
            "drivers": list(drivers),
            "sources": names,
            "labels": ["product"],
        }
    return entries, counts


def in_tier(tier: str, entry: dict) -> bool:
    """Membership of a candidate in a registered family expansion."""
    if tier in {"A4", "B4", "B_all"}:
        return tier in entry["labels"]
    allowed = {"B_all", "lag2" if tier == "B_all_lag2" else "lag3"}
    if tier == "B_all_lag3_product":
        allowed.add("product")
    return bool(allowed.intersection(entry["labels"]))


def forecast(kind: str, model: dict, row: dict, target: str) -> np.ndarray:
    """Consume permitted initial value and controls only."""
    module = {"scalar": scalar, "lag": latent, "product": nonlinear}[kind]
    return module.forecast(model, **pilot.inputs(row, target))


def fit_endpoint(entry: dict, rows: list[dict], target: str, scale: float) -> dict:
    """Return a finite-budget endpoint and its common equal-event rollout loss."""
    try:
        kind = entry["kind"]
        if kind == "scalar":
            spec = {"target": target, "terms": entry["terms"], "equivalent_supports": 1}
            model = scalar.refit(spec, rows, max_nfev=30)
        elif kind == "lag":
            model = latent.fit(
                rows, target, tuple(entry["drivers"]), max_nfev=36, starts=3
            )
        else:
            model = nonlinear.fit(rows, target, tuple(entry["drivers"]), max_nfev=30)
        losses = []
        for row in rows:
            pred = forecast(kind, model, row, target)
            losses.append(
                float(np.mean(((pred - row["targets"][target]) / scale) ** 2))
            )
        loss = fmean(losses)
        if not math.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        return {"model": model, "fit_mean_event_nmse": loss}
    except FIT_ERRORS as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def score_event(kind: str, model: dict, row: dict, target: str, scale: float) -> dict:
    """Score one complete forecast, preserving inapplicable features."""
    try:
        values = forecast(kind, model, row, target)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = shapes.measure_shape(
                row["time"], row["targets"][target], values, scale
            )
        if not math.isfinite(result["nmse"]) or result["nmse"] < 0:
            raise ValueError("An event needs finite nonnegative NMSE")
        return {"features": result["features"], "nmse": result["nmse"]}
    except FIT_ERRORS as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def panel_summary(panel: dict, base: dict) -> dict:
    """Describe the independently scored confirmation events including any failures."""
    if any("error" in s for s in panel.values()):
        return {"events": panel, "status": "forecast_failure"}
    unavailable = sorted(e for e in panel if "error" in base[e])
    lost = [
        [e, f]
        for e in panel
        if e not in unavailable
        for f, v in base[e]["features"].items()
        if v is True and panel[e]["features"][f] is False
    ]
    return {
        "events": panel,
        "mean_nmse": fmean(v["nmse"] for v in panel.values()),
        "failed_features": sum(
            x is False for v in panel.values() for x in v["features"].values()
        ),
        "lost_parent_passes": lost,
        "parent_comparison_unavailable": unavailable,
    }


def _parent_scores(
    stage: str, model: dict, rows: list[dict], target: str, scale: float
) -> dict:
    """Fail with event IDs when the parent cannot define the registered objective."""
    scores = {r["id"]: score_event("scalar", model, r, target, scale) for r in rows}
    errors = [f"{e}: {s['error']}" for e, s in scores.items() if "error" in s]
    if errors:
        raise ValueError(f"Parent {stage} scoring failed on " + ", ".join(errors))
    return scores


def experiment(root: Path, public: Path, verify: bool = False) -> dict:
    """Resume the training experiment and optionally run both exhaustive controls."""
    rows = pilot.load_rows(public, "train")
    target, units = pilot.metadata(public)
    ids = sorted(rows)
    if len(ids) != 16:
        raise ValueError("The registered rehearsal requires sixteen training events")
    # The equality proof uses piecewise-linear interpolation between samples.
    prompt = (public / "proposer_prompt.txt").read_text()
    if "continuous piecewise-linear" not in prompt:
        raise ValueError(
            "This rehearsal requires continuous piecewise-linear supplied inputs"
        )
    fitting = [rows[k] for k in ids[::2]]
    selection, confirmation = ids[1::4], ids[3::4]
    names = sorted(fitting[0]["supplied"])
    entries, counts = roster(target, names, units)
    scale = float(np.std(np.concatenate([r["targets"][target] for r in fitting])))
    if scale <= 0:
        raise ValueError("A positive training target variance is required")
    paths = [
        Path(m.__file__)
        for m in (
            pilot,
            selector,
            nonlinear,
            scalar,
            latent,
            screening,
            shapes,
            ordered_driver_certificate,
            affine_direction_certificate,
        )
    ]
    files = [
        public / n for n in ("train.json", "proposer_prompt.txt", "specification.json")
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "finite-protected-shape-revision-2",
            "files": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files + paths + [Path(__file__)]
            },
            "versions": [platform.python_version(), np.__version__, scipy.__version__],
            "fit": ids[::2],
            "selection": selection,
            "confirmation": confirmation,
            "tiers": list(TIERS),
            "entries": entries,
            "counts": counts,
            "fit_nmse_limit": NMSE_LIMIT,
            "selection_rule": (
                "preserve parent passes, minimize failed cells, then summed event NMSE"
            ),
            "optimizer_limits": {"scalar": 30, "lag": [3, 36], "product": 30},
            "shape_tolerances": shapes.SHAPE_POLICY,
            "assumptions": (
                "Exact samples, linear input interpolation, observed target initial, "
                "shared hidden initial values and parameters."
            ),
        },
    )
    sig = plan["artifact_sha256"]
    parent = pilot.checkpoint(
        root,
        "parent",
        sig,
        lambda: scalar.search(
            fitting, target, units, allow_increments=False, **pilot.BUDGET
        )["models"][0],
    )
    parent_id = parent["id"]
    if parent_id not in entries:
        raise ValueError("The parent support is absent from the candidate roster")
    # Keep the pilot's fitted vector as the parent endpoint.
    base_f = _parent_scores("fitting", parent, fitting, target, scale)
    if fmean(v["nmse"] for v in base_f.values()) > NMSE_LIMIT:
        raise ValueError(
            "The parent misses the registered training-fidelity constraint"
        )
    base_s = _parent_scores(
        "selection", parent, [rows[e] for e in selection], target, scale
    )
    bounds = {}
    excluded, endpoints = (
        {},
        {
            parent_id: {
                "model": parent,
                "fit_mean_event_nmse": fmean(v["nmse"] for v in base_f.values()),
            }
        },
    )
    outcomes = {}

    def fitted(key):
        return pilot.checkpoint(
            root / "fits",
            content_hash(key),
            sig,
            lambda: fit_endpoint(entries[key], fitting, target, scale),
        )

    for key, entry in entries.items():
        sources = tuple(entry["sources"])
        if sources not in bounds:
            bounds[sources] = pilot.checkpoint(
                root / "bounds",
                content_hash(sources),
                sig,
                lambda sources=sources: screening.prefit_bound(
                    fitting, target, sources
                ),
            )
        lower = bounds[sources]["mean_event_nmse_lower_bound"]
        if lower is not None and lower > NMSE_LIMIT:
            if key == parent_id:
                raise ValueError(
                    "A pre-fit exclusion contradicts the measured parent endpoint"
                )
            excluded[key] = lower
            outcomes[key] = "prefit_excluded"
            continue
        endpoint = endpoints[key] if key == parent_id else fitted(key)
        if "error" in endpoint:
            outcomes[key] = "fit_failed"
        elif endpoint["fit_mean_event_nmse"] > NMSE_LIMIT:
            outcomes[key] = "endpoint_missed_limit"
        else:
            outcomes[key] = "endpoint_admitted"
            endpoints[key] = endpoint
    qualification = {}
    for label in (*TIERS, "A_all"):
        keys = [
            k
            for k, v in entries.items()
            if (in_tier(label, v) if label != "A_all" else label in v["labels"])
        ]
        qualification[label] = {
            "unique": len(keys),
            "statuses": dict(Counter(outcomes[k] for k in keys)),
        }
    sealed_write(
        root / "qualification.json",
        {
            "plan": sig,
            "source_bounds": [{"sources": list(k), **v} for k, v in bounds.items()],
            "outcomes": outcomes,
            "tiers": qualification,
        },
    )

    def evaluate(key: str, event: str) -> dict:
        return pilot.checkpoint(
            root / "scores" / content_hash(key),
            event,
            sig,
            lambda: score_event(
                entries[key]["kind"],
                endpoints[key]["model"],
                rows[event],
                target,
                scale,
            ),
        )

    result = {}
    budget_example = None
    for tier in TIERS:
        pool = sorted(
            (k for k in endpoints if k != parent_id and in_tier(tier, entries[k])),
            key=lambda k: (endpoints[k]["fit_mean_event_nmse"], k),
        )
        result[tier] = selector.select_revision(parent_id, base_s, pool, evaluate)
        if tier == TIERS[-1]:
            budget_example = selector.select_revision(
                parent_id,
                base_s,
                pool,
                evaluate,
                max_evaluations=len(pool) * len(selection) // 4,
            )
        if verify:
            oracle = selector.select_revision(
                parent_id, base_s, pool, evaluate, exhaustive=True
            )
            if (
                result[tier]["incumbent"] != oracle["incumbent"]
                or not result[tier]["certified"]
            ):
                raise ValueError(
                    f"Selection disagrees with exhaustive control for {tier}"
                )
    sealed_write(
        root / "selection.json",
        {"plan": sig, "tiers": result, "quarter_budget": budget_example},
    )
    base_c = {
        e: score_event("scalar", parent, rows[e], target, scale) for e in confirmation
    }
    panels = {parent_id: panel_summary(base_c, base_c)}
    for row in result.values():
        key = row["selected"]
        if key not in panels:
            panels[key] = panel_summary(
                {e: evaluate(key, e) for e in confirmation}, base_c
            )
    summary = {
        "plan": sig,
        "parent": parent_id,
        "qualification": qualification,
        "selection": {
            k: {
                f: v[f]
                for f in (
                    "selected",
                    "certified",
                    "incumbent",
                    "evaluations",
                    "exhaustive_evaluations",
                )
            }
            for k, v in result.items()
        },
        "confirmation": panels,
    }
    sealed_write(root / "summary.json", summary)
    if verify:
        audit = Counter()
        for key in excluded:
            result_fit = fitted(key)
            value = result_fit.get("fit_mean_event_nmse")
            if value is None:
                audit["failed_optimizer_endpoint"] += 1
            elif value <= NMSE_LIMIT:
                raise ValueError(f"Incorrect pre-fit exclusion for {key}")
            else:
                audit["finite_endpoint_over_limit"] += 1
        sealed_write(
            root / "oracle.json",
            {
                "plan": sig,
                "excluded_fits": dict(audit),
                "checked_tiers": list(TIERS),
                "all_winners_match": True,
            },
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--public", type=Path, default=DEFAULT_PUBLIC)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Fit excluded models and score every admitted revision exhaustively",
    )
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(args.root, args.public, args.verify)
    print(
        json.dumps(
            {
                "parent": result["parent"],
                "selected": {k: v["selected"] for k, v in result["selection"].items()},
                "report": str(args.root / "summary.json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
