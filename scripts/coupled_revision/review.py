"""Re-evaluate all outputs and intervention contrasts independently of fitting."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean

import numpy as np

from autoformalism.research import (
    candidate_fitting,
    fit_contrasts,
    fit_feedback,
    fit_protection,
)
from autoformalism.research.integrated_forecast import inputs
from scripts.forecast_all import score
from scripts.shape_screen import diagnose

from . import numeric, system


def split(rows, targets, y):
    pieces = np.split(y, np.cumsum([len(r["time"]) for r in rows])[:-1])
    return [
        {k: v.tolist() for k, v in zip(targets, data.T, strict=True)} for data in pieces
    ]


def _miss(v):
    return (v["trajectory_id"], v["target"], v["kind"], v["index"], v["error"] > 0)


def lost(old, new):
    """Use common safeguards plus a cap on displacement of a protected extremum."""
    issues = set(fit_protection.violations(old, new))
    for name in old["per_target"]:
        worst = max(v[name] for v in old["events"].values())
        after = max(v[name] for v in new["events"].values())
        if after > worst + fit_protection.ROUND_OFF:
            issues.add("worst/" + name)
    previous = {_miss(v) for v in old["repeated"]}
    if any(_miss(v) not in previous for v in new["repeated"]):
        issues.add("new_signed_miss")
    for x, y in zip(old["contrasts"]["pairs"], new["contrasts"]["pairs"], strict=True):
        if x["mandatory"] and x["adequate"] and x["informative"]:
            before = abs(x["observed"] - x["predicted"])
            delta = 0.01 * abs(x["observed"])
            if abs(y["predicted"] - x["observed"]) > before + delta + 1e-12:
                issues.add("rare_amplitude/" + x["driver"] + "/" + x["target"])
    return sorted(issues)


def domains(
    record: dict, team: system.System, model: dict, curve: numeric.Forecast
) -> list[str]:
    problems = []
    for i, k in enumerate(team.law.targets):
        d = record["domains"].get(k, "unassessed")
        if (d == "positive" and curve.minimum[i] <= 0.0) or (
            d == "nonnegative" and curve.minimum[i] < -1e-10
        ):
            problems.append("domain/" + k)
    for idx in team.contract.stores:
        if curve.low[idx] < -1e-10:
            problems.append("negative_storage/" + team.law.levels[idx])
    if team.contract.fixed_decay:
        limits = np.array([1.0 / model["point"][9], 1.0, 1.0])
        if np.any(np.maximum(abs(curve.low[:3]), abs(curve.high[:3])) > limits + 1e-6):
            problems.append("state_box")
    return problems


@dataclass
class Study:
    team: system.System
    rows: list[dict]
    record: dict
    scales: dict
    sd: np.ndarray
    observations: list[np.ndarray]
    expected: list[np.ndarray]

    @classmethod
    def make(cls, record, rows, expected):
        if (
            not rows
            or len(rows) != len(expected)
            or any(
                r.get("split", "train") != "train"
                or r["trajectory_id"].startswith(("val_", "test_", "validation_"))
                for r in rows
            )
        ):
            raise ValueError("Require the complete training set")
        team = system.System.load(record, [inputs(r) for r in rows])
        names = team.law.targets
        scales = score._scales(rows)
        sd = np.asarray([scales[n] for n in names])
        if not np.isfinite(sd).all() or min(sd) <= 0.0:
            raise ValueError("Undefined mean normalized error")
        return cls(
            team,
            rows,
            record,
            scales,
            sd,
            diagnose.arrays([r["targets"] for r in rows], names),
            diagnose.arrays(expected, names),
        )

    def grid(self):
        rounds, parts = diagnose.bound(
            self.team.law, self.expected, self.observations, self.sd
        )
        if parts is None or parts > 32:
            raise ArithmeticError("Could not confirm parent within two grids")
        return {"probes": rounds, "fit": parts // 2, "check": parts, "fine": 2 * parts}

    def scores(self, curves):
        """Post-start pooled-SD NMSE, equal event and target weights."""
        results = [
            score.error(
                r, {"status": "forecast", "predicted": y, "warnings": []}, self.scales
            )
            for r, y in zip(self.rows, curves, strict=True)
        ]
        if any(q["nmse"] is None for q in results):
            raise ArithmeticError("Invalid score")
        return {
            "events": {
                r["trajectory_id"]: q["per_target"]
                for r, q in zip(self.rows, results, strict=True)
            },
            "nmse": fmean(q["nmse"] for q in results),
            "worst": max(q["nmse"] for q in results),
            "per_target": {
                t: fmean(q["per_target"][t] for q in results) for t in self.scales
            },
        }

    def report(self, model, curve):
        names = self.team.law.targets
        curves = split(self.rows, names, curve.y)
        views = [
            {
                "trajectory_id": r["trajectory_id"],
                "time": r["time"],
                "observed": r["targets"],
                "predicted": q,
            }
            for r, q in zip(self.rows, curves, strict=True)
        ]
        points, events = fit_feedback.landmarks(views, self.scales)
        active = candidate_fitting._persistent([{"points": points}])
        drivers = list(self.rows[0]["inputs"])
        # Every external input is *checked* for a rare response. This does
        # not infer any scientific obligation from its mere presence.
        contract = {
            "external_inputs": drivers,
            "required_inputs": drivers,
            "targets": names,
        }
        pairs = fit_contrasts.assess(contract, self.rows, views, self.scales)
        return self.scores(curves) | {
            "minimum": dict(zip(names, curve.minimum.tolist(), strict=True)),
            "reasons": domains(self.record, self.team, model, curve),
            "contrasts": pairs,
            "landmarks": events,
            "repeated": active,
        }

    def review(self, model, grid):
        """Evaluate an immutable checkpoint on two independent step counts."""
        structural = self.team.structural(model)
        if not (structural["eligible"] and structural["support"]):
            return {
                "structural": structural,
                "integrations": 0,
                "problems": ["graph_or_contract"],
            }
        if any(g == 0.0 for g in model["point"][len(self.team.law.point) :]):
            return {"integrations": 0, "problems": ["inactive_edit"]}
        fine = None
        problems = []
        for j, key in enumerate(("check", "fine"), 1):
            try:
                curve = numeric.replay(self.team, model, grid[key])
                problems.extend(domains(self.record, self.team, model, curve))
                if key == "check":
                    normal = curve.y
                    estimate = self.scores(
                        split(self.rows, self.team.law.targets, normal)
                    )["nmse"]
                else:
                    fine = curve
            except (ArithmeticError, np.linalg.LinAlgError):
                return {"integrations": j, "problems": ["nonfinite"]}
        gap = float(np.max(abs(fine.y - normal) / self.sd))
        if gap > 1e-5:
            problems.append("grid_unresolved")
        starts = np.cumsum([0, *[len(r["time"]) for r in self.rows][:-1]])
        for name in self.record["measured_starts"]:
            k = self.team.law.targets.index(name)
            first = np.array([q[0, k] for q in self.observations])
            if not np.allclose(fine.y[starts, k], first, atol=1e-9, rtol=1e-10):
                problems.append("initial/" + name)
        return {
            "integrations": 2,
            "problems": sorted(set(problems)),
            "gap": gap,
            "check_nmse": estimate,
            "structural": structural,
            "report": self.report(model, fine),
        }


def compare(trial, original, incumbent) -> list[str]:
    issues = set(trial["problems"])
    if "report" not in trial:
        return sorted(issues)
    current = incumbent["report"]
    result = trial["report"]
    gain = current["nmse"] - result["nmse"]
    coarse = incumbent["check_nmse"] - trial["check_nmse"]
    if min(gain, coarse) <= max(1e-12, 2 * abs(coarse - gain)):
        issues.add("no_stable_improvement")
    for base in (original, incumbent):
        issues.update(lost(base["report"], result))
    return sorted(issues)
