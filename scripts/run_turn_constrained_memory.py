"""Refit the same nominated memory with and without measured turn constraints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting import concentration_profile
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import constrained_memory_fit as profile
from autoformalism.research import memory_turn_capacity as capacity
from autoformalism.research import memory_turn_constraints as constraints
from scripts import replay_automatic_memory as prior_replay
from scripts import run_automatic_memory as prior

RATE_POINTS = 5
ARMS = ("unconstrained", "constrained")


def _panels(rows: dict) -> dict:
    ids = sorted(rows)
    if len(ids) != 16:
        raise ValueError("Expected the sixteen upstream training events")
    return {"fitting": ids[::2], "selection": ids[1::4], "confirmation": ids[3::4]}


def _forecast(model: dict, row: dict, target: str) -> np.ndarray:
    initial_only = row | {"targets": {target: row["targets"][target][:1]}}
    return prior.forecast(model, initial_only, target)


def _scores(model: dict | None, error: str, rows: list, target: str, scale: float):
    if model is None:
        return {"events": {r["id"]: {"error": error} for r in rows}}
    return prior.assess(model, rows, target, scale)


def _measure(
    row: dict, f: list, s: list, target: str, scale: float, trigger: dict, bounds: list
) -> dict:
    model = row.get("model")
    error = row.get("error", "no_verified_endpoint")
    panels = {
        name: _scores(model, error, events, target, scale)
        for name, events in (("fitting", f), ("selection", s))
    }
    holds = prior.held_forecast(model, f, target, trigger) if model else []
    audit = None
    if model and all("error" not in h for h in holds):
        needed = {b["event"] for b in bounds}
        audit = constraints.audit_turns(
            bounds,
            {r["id"]: _forecast(model, r, target) for r in f if r["id"] in needed},
        )
    if (
        row["method"] == "constrained"
        and model
        and (audit is None or not audit["passed"])
    ):
        raise ValueError("A constrained endpoint failed the independent rollout audit")
    return (
        row
        | panels
        | {
            "holds": holds,
            "turns_reproduced": bool(model)
            and all(h["reproduces_both"] for h in holds),
            "margin_audit": audit,
        }
    )


def experiment(root: Path, public: Path, source: Path, *, replay: bool = False) -> dict:
    """Reuse the previous training choice. Seal a new comparison before scoring C.

    Replay reads fit checkpoints and reconstructs every score including the
    selector verdict. Removing the source confirmation report has no effect.
    """

    def immutable(name, data):
        path = root / name
        if replay and not path.exists():
            raise ValueError(f"Missing sealed comparison artifact {name}")
        return sealed_write(path, data)

    old_plan = sealed_read(source / "plan.json")
    if old_plan["protocol"] != "automatic-memory-training-1":
        raise ValueError("Expected the original public memory protocol")
    prior_replay._verify_inputs(public, old_plan)
    spec = read_seal(public / "specification.json")
    units, unsupported = prior.contract(
        spec, (public / "proposer_prompt.txt").read_text()
    )
    # Include the numerical decision code. Plotting cannot affect an endpoint.
    files = [
        Path(__file__),
        Path(prior_replay.__file__),
        Path(profile.__file__),
        Path(constraints.__file__),
        Path(capacity.__file__),
        Path(concentration_profile.__file__),
    ]
    plan = immutable(
        "plan.json",
        {
            "protocol": "turn-constrained-memory-1",
            "upstream_plan": old_plan["artifact_sha256"],
            "code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "rate_points": RATE_POINTS,
            "arms": list(ARMS),
            "bounds": "observed signed excursion minus twice the endpoint tolerance",
            "profile": "shared rate pairs; select minimum fitting loss in each arm",
            "schedule": "each arm retains old actions and adds its fitted lags",
            "selection": "original F/S criteria within arm; seal before C",
            "diagnostic": "least F+S mean NMSE among eligible new constrained lags",
            "capacity": "check analytic obstructions and fit every nominated lag",
        },
    )
    sig = plan["artifact_sha256"]
    info = {
        "plan": sig,
        "task": spec.get("benchmark_id", public.name),
        "public_mechanisms": prior.obligations.mechanism_status(
            prior.obligations.public_obligations(spec["public_prompt"])
        ),
    }
    if unsupported:
        return immutable(
            "summary.json", info | {"status": "unsupported", "reason": unsupported}
        )
    rows = prior.fixed.pilot.load_rows(public, "train")
    if len(rows) != 16:
        return immutable(
            "summary.json",
            info
            | {"status": "unsupported", "reason": "requires_sixteen_training_events"},
        )
    partitions = _panels(rows)
    f = [rows[k] for k in partitions["fitting"]]
    s = [rows[k] for k in partitions["selection"]]
    target = spec["targets"][0]
    scale = float(np.std(np.concatenate([r["targets"][target] for r in f])))
    if not np.isfinite(scale) or scale <= 0:
        return immutable(
            "summary.json",
            info
            | {"status": "unsupported", "reason": "requires_positive_fitting_variance"},
        )

    upstream = {
        k: sealed_read(source / f"{k}.json") for k in ("trigger", "roster", "choice")
    }
    if any(r["plan"] != old_plan["artifact_sha256"] for r in upstream.values()):
        raise ValueError("Source decision or roster belongs to another plan")
    receipt = upstream["roster"]["roster"]
    old = upstream["choice"]["candidates"]
    if set(old) != set(receipt["actions"]) or any(
        any(old[k][field] != v for field, v in action.items())
        for k, action in receipt["actions"].items()
    ):
        raise ValueError("Source endpoints do not match the registered action roster")

    common = {
        "supplied_names": spec["external_inputs"],
        "interpolation": "continuous_piecewise_linear",
        "exact_observations": True,
        "min_uniform_error": 0.5
        * scale
        * prior.fixed.shapes.SHAPE_POLICY["absolute_floor_training_sd"],
    }
    trigger = prior.turns.constant_input_turns(f, target, **common)
    if trigger != upstream["trigger"]["trigger"]:
        raise ValueError(
            "Training-only reversal detector disagrees with its sealed source"
        )
    bounds = constraints.turn_constraints(f, target, trigger)
    proof = capacity.one_lag_turn_capacity(f, target, **common)
    evidence = immutable(
        "evidence.json",
        {
            "plan": sig,
            "source_receipts": {k: v["artifact_sha256"] for k, v in upstream.items()},
            "trigger": trigger,
            "bounds": bounds,
            "capacity": proof,
        },
    )
    candidates = {}
    fits = {}
    for key, archived in sorted(old.items()):
        action = receipt["actions"][key]
        row = action | {k: archived[k] for k in ("model", "error") if k in archived}
        baseline = _measure(
            row | {"method": "archived", "source": key},
            f,
            s,
            target,
            scale,
            trigger,
            bounds,
        )
        if any(
            baseline[k] != archived[k]
            for k in ("fitting", "selection", "holds", "turns_reproduced")
        ):
            raise ValueError("Original forecast, feature or training score differs")
        candidates[key] = baseline
        if not bounds or row["kind"] != "lag" or "model" not in row:
            continue
        identity = prior.fixed.content_hash([evidence["artifact_sha256"], key])
        path = root / "fits" / f"{identity}.json"
        if replay and not path.exists():
            raise ValueError(f"Missing fit receipt for {key}")

        def fit(m=row["model"]):
            return profile.profile_memory(m, f, bounds, rate_points=RATE_POINTS)

        result = prior.fixed.pilot.checkpoint(root / "fits", identity, identity, fit)
        fits[key] = {
            "receipt": str(path.relative_to(root)),
            "digest": sealed_read(path)["artifact_sha256"],
        }
        for arm in ARMS:
            win = result["winners"][arm]
            out = (
                {"model": win["model"]}
                if win is not None
                else {"error": "No verified endpoint on the rate grid"}
            )
            new = _measure(
                action | out | {"method": arm, "source": key},
                f,
                s,
                target,
                scale,
                trigger,
                bounds,
            )
            if (
                arm == "constrained"
                and "model" in new
                and proof["drivers"][action["drivers"][0]]["strict_turns_impossible"]
            ):
                raise ValueError(
                    "Verified forecast contradicts the analytic obstruction"
                )
            candidates[f"{key}|{arm}"] = new

    minima = sorted(k for k, v in receipt["starts"].items() if "minimum" in v["roles"])
    decisions = {}
    for arm in ("archived", *ARMS):
        pool = {k: r for k, r in candidates.items() if r["method"] in {"archived", arm}}
        decisions[arm] = prior.selection_policy.select_forecasts(pool, minima)
    legacy = upstream["choice"]["choice"]
    if any(legacy[k] != v for k, v in decisions["archived"].items()):
        raise ValueError("Could not reproduce previous forecast selection")
    new_lags = [
        k
        for k, r in candidates.items()
        if r["method"] == "constrained"
        and r["start"] in minima
        and "model" in r
        and all("mean_nmse" in r[p] for p in ("fitting", "selection"))
    ]
    example = min(
        new_lags,
        key=lambda k: (
            sum(candidates[k][p]["mean_nmse"] for p in ("fitting", "selection")),
            k,
        ),
        default=None,
    )
    choice = immutable(
        "choice.json",
        {
            "evidence": evidence["artifact_sha256"],
            "fits": fits,
            "decisions": decisions,
            "candidates": candidates,
            "diagnostic": example,
        },
    )
    c = [rows[k] for k in partitions["confirmation"]]
    scored = {
        k: r
        | {
            "confirmation": _scores(
                r.get("model"), r.get("error", "no_verified_endpoint"), c, target, scale
            )
        }
        for k, r in candidates.items()
    }
    summary = immutable(
        "summary.json",
        info
        | {
            "status": "complete",
            "nomination_reason": receipt["reason"],
            "events": partitions,
            "target": target,
            "unit": units[target],
            "scale": scale,
            "fits": fits,
            "starts": receipt["starts"],
            "choice": choice["artifact_sha256"],
            "decisions": decisions,
            "diagnostic": example,
            "evidence": evidence["artifact_sha256"],
            "actions": scored,
        },
    )
    if replay:
        sealed_write(
            root / "replay.json",
            {
                "summary": summary["artifact_sha256"],
                "status": "verified",
                "optimizer_calls": 0,
                "fitted_endpoints": sum("model" in r for r in scored.values()),
                "scored_event_forecasts": len(rows)
                * sum("model" in r for r in scored.values()),
            },
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "root", "public"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(args.root, args.public, args.source, replay=args.replay)
        if args.report:
            from scripts.report_turn_constrained_memory import render

            render(args.root, args.public, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "task": result["task"],
                "choices": {
                    k: v["reason"] for k, v in result.get("decisions", {}).items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
