"""Replay sealed memory forecasts and training decisions without optimization."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import fmean

import numpy as np
import scipy

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_memory as run

fixed = run.fixed


def _equal(actual, expected, label: str) -> None:
    if actual != expected:
        raise ValueError(f"Replay mismatch in {label}")


def _verify_inputs(public: Path, plan: dict) -> None:
    """Require the recorded source and public-input inventory, including the driver."""
    _equal(
        run.input_hashes(public), plan["inputs_and_code"], "source or released inputs"
    )
    _equal(
        plan["versions"],
        [platform.python_version(), np.__version__, scipy.__version__],
        "numerical environment",
    )


def _scores(model: dict, panel: list, target: str, scale: float) -> tuple[dict, dict]:
    """Forecast with only the observed initial and score each reproduced curve."""
    events, hashes = {}, {}
    for row in panel:
        key = row["id"]
        truth = row["targets"][target]
        initial_only = row | {"targets": {target: [truth[0]]}}
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                curve = run.forecast(model, initial_only, target)
                score = fixed.shapes.measure_shape(row["time"], truth, curve, scale)
            if not np.isfinite(score["nmse"]):
                raise ValueError("Nonfinite forecast loss")
            events[key] = {"features": score["features"], "nmse": score["nmse"]}
            hashes[key] = content_hash(curve.tolist())
        except fixed.FIT_ERRORS as exc:
            events[key] = {"error": f"{type(exc).__name__}: {exc}"}
    panel_result = (
        {"status": "forecast_failure"}
        if any("error" in v for v in events.values())
        else {"mean_nmse": fmean(v["nmse"] for v in events.values())}
    )
    return {"events": events, **panel_result}, hashes


def _choose(candidates: dict, starts: dict, limit: float) -> dict:
    minima = sorted(k for k, s in starts.items() if "minimum" in s["roles"])
    choice = run.selection_policy.select_forecasts(candidates, minima, nmse_limit=limit)
    eligible_lags = [
        (r["fitting"]["mean_nmse"] + r["selection"]["mean_nmse"], k)
        for k, r in candidates.items()
        if r["kind"] == "lag"
        and r["start"] in minima
        and all("mean_nmse" in r[p] for p in ("fitting", "selection"))
    ]
    choice["diagnostic_lag"] = min(eligible_lags)[1] if eligible_lags else None
    return choice


def replay(root: Path, public: Path) -> dict:
    """Replay a frozen experiment from plan, choice, summary and the public packet."""
    plan, summary = (sealed_read(root / f"{name}.json") for name in ("plan", "summary"))
    _equal(plan["protocol"], "automatic-memory-training-1", "plan protocol")
    _equal(summary["protocol"], plan["protocol"], "summary protocol")
    _equal(summary["plan"], plan["artifact_sha256"], "summary upstream identity")
    _verify_inputs(public, plan)
    evidence = {
        "protocol": "automatic-memory-replay-1",
        "plan": plan["artifact_sha256"],
        "summary": summary["artifact_sha256"],
        "optimizer_calls": 0,
        "source_identity_checked": True,
    }
    spec = read_seal(public / "specification.json")
    units, unsupported = run.contract(
        spec, (public / "proposer_prompt.txt").read_text()
    )
    rows = {}
    panel_ids = {}
    if not unsupported:
        target = spec["targets"][0]
        rows = fixed.pilot.load_rows(public, "train")
        ids = sorted(rows)
        if len(ids) == 16:
            panel_ids = {
                "fitting": ids[::2],
                "selection": ids[1::4],
                "confirmation": ids[3::4],
            }
            scale = float(
                np.std(
                    np.concatenate(
                        [rows[k]["targets"][target] for k in panel_ids["fitting"]]
                    )
                )
            )
            if not np.isfinite(scale) or scale <= 0:
                unsupported = "requires_positive_fitting_variance"
        else:
            unsupported = "requires_sixteen_training_events"
    if unsupported:
        _equal(
            (summary["status"], summary.get("reason")),
            ("unsupported", unsupported),
            "unsupported public contract",
        )
        if (root / "choice.json").exists():
            raise ValueError("Unsupported run unexpectedly contains a model choice")
        return sealed_write(
            root / "replay.json",
            evidence
            | {
                "status": "unsupported_reproduced",
                "reason": unsupported,
                "candidates": 0,
                "forecasts_verified": 0,
            },
        )
    _equal(summary["status"], "complete", "completed status")
    _equal(
        (summary["target"], summary["unit"]), (target, units[target]), "public target"
    )
    _equal(summary["events"], panel_ids, "training partitions")
    _equal(summary["scale"], scale, "fitting target scale")
    choice = sealed_read(root / "choice.json")
    _equal(choice["plan"], plan["artifact_sha256"], "choice upstream identity")
    _equal(summary["choice_seal"], choice["artifact_sha256"], "choice identity")
    _equal(summary["choice"], choice["choice"], "original decision")
    panels = {p: [rows[k] for k in ids] for p, ids in panel_ids.items()}
    trigger = run.turns.constant_input_turns(
        panels["fitting"],
        target,
        supplied_names=spec["external_inputs"],
        interpolation="continuous_piecewise_linear",
        exact_observations=True,
        min_uniform_error=0.5
        * scale
        * plan["shape_policy"]["absolute_floor_training_sd"],
    )
    _equal(summary["trigger"], trigger, "training trigger")
    candidates = choice["candidates"]
    _equal(candidates.keys(), summary["actions"].keys(), "candidate inventory")
    rescored, curves = {}, {}
    for key, row in candidates.items():
        archived = summary["actions"][key]
        _equal(
            {k: v for k, v in archived.items() if k != "confirmation"},
            row,
            "sealed candidate " + key,
        )
        assessments = {}
        curves[key] = {}
        for p in ("fitting", "selection"):
            if "model" in row:
                score, hashes = _scores(row["model"], panels[p], target, scale)
                curves[key].update(hashes)
            else:
                score = {"events": {k: {"error": row["error"]} for k in panel_ids[p]}}
            _equal(row[p], score, f"{p} event scores for {key}")
            assessments[p] = score
        holds = (
            run.held_forecast(row["model"], panels["fitting"], target, trigger)
            if "model" in row
            else []
        )
        _equal(holds, row["holds"], f"hold forecasts for {key}")
        turns = "model" in row and all(h["reproduces_both"] for h in holds)
        _equal(turns, row["turns_reproduced"], f"turn verdict for {key}")
        rescored[key] = row | assessments | {"turns_reproduced": turns}
    reproduced = _choose(rescored, summary["starts"], plan["nmse_limit"])
    _equal(reproduced, choice["choice"], "training-only selection")
    for key, row in candidates.items():
        if "model" in row:
            score, hashes = _scores(row["model"], panels["confirmation"], target, scale)
            curves[key].update(hashes)
        else:
            score = {"status": "fit_failed"}
        _equal(
            score, summary["actions"][key]["confirmation"], f"confirmation for {key}"
        )
    return sealed_write(
        root / "replay.json",
        evidence
        | {
            "status": "verified",
            "choice": choice["artifact_sha256"],
            "selected": reproduced["selected"],
            "selection_reason": reproduced["reason"],
            "diagnostic_lag": reproduced["diagnostic_lag"],
            "candidates": len(candidates),
            "forecasts_verified": sum(len(v) for v in curves.values()),
            "curve_sha256": curves,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.root, args.public)
    print(
        json.dumps({k: v for k, v in result.items() if k != "curve_sha256"}, indent=2)
    )


if __name__ == "__main__":
    main()
