"""Check event concentration and rate-bound sensitivity after both fits settle."""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import retry_revision_rates as retry
from scripts import run_revision_feasibility as pilot
from scripts.run_public_cstr_discovery import checkpoint


def _fits(root: Path, digest: str) -> dict:
    frozen = sealed_read(root / "frozen.json")
    if frozen["artifact_sha256"] != digest:
        raise ValueError("Unexpected fitting panel")
    records = {}
    for key, expected in frozen["fits"].items():
        record = sealed_read(root / "fits" / f"{key}.json")
        if record["artifact_sha256"] != expected:
            raise ValueError("Changed fitting result")
        records[key] = record["result"]
    return records


def endpoint(first: dict, extra: dict | None) -> tuple[str, dict, dict]:
    """Use the same resolved policy everywhere, with retries only on failures."""
    stable = first["reviews"]["resolved"]["both_responses_stable"]
    if stable != (extra is None):
        raise ValueError("Retry membership differs")
    case, name = (first, "resolved") if stable else (extra, extra["selected"])
    review = case["reviews"].get(name)
    arm = case["arms"][name]
    if (
        not review
        or not review["both_responses_stable"]
        or arm["loss"] > first["arms"]["prior"]["loss"]
    ):
        raise ValueError("Unconfirmed training endpoint")
    return name, arm, review


def rate_probe(obj, params: dict) -> list[dict]:
    """Trace a fixed gain/rate ratio on fine grids without selecting a new fit."""
    e = obj.engine
    rate = pilot.coordinates.identify(obj)
    point = e.vector(params)
    result = []
    for steps in (8, 16):
        model = solver._Rollout(e.graph, e.formula, e.names, steps)
        records = [model.record(r) for r in e.rows]
        for factor in (0.5, 1.0, 2.0, 4.0):
            k = rate.value(point) * factor
            values = model.run(records, rate.change(point, k))
            errors = obj.residual(solver._residual(values, e.obs, e.scale), True)
            if not np.isfinite(errors).all():
                raise ArithmeticError("Nonfinite fine-grid probe")
            result.append(
                {
                    "steps": steps,
                    "rate": k,
                    "loss": float(errors @ errors / e.obs.size),
                    "sampled_domain": e._admissible(values),
                }
            )
    return result


def screen(obj, params: dict) -> dict:
    """Keep unresolved columns visible, including those without a dominant event."""
    e = obj.engine
    info = e.information(params)
    keys = e.spec["revision"]["free"]
    return {
        "status": info["status"],
        "calls": info["calls"],
        "asymmetric": info.get("asymmetric", []),
        "terms": {k: info.get("concentrated", {}).get(k) for k in keys},
    }


def _audit(inputs, first: dict, extra: dict | None) -> dict:
    name, arm, review = endpoint(first, extra)
    obj = pilot.search.prepare(*inputs, pilot.search.SETTINGS["seed"])
    params = arm["fit"]["parameters"]
    old = first["arms"]["prior"]["metrics"]["by_event"]
    new = arm["metrics"]["by_event"]
    if set(old) != set(new) or set(old) != {r.trajectory_id for r in obj.engine.rows}:
        raise ValueError("Different event membership")
    return {
        "policy": name,
        "screen": screen(obj, params),
        "early_doses": review["agreed_early_doses"],
        "persistent_early": review["persistent_early"],
        "event_regressions": sorted(k for k in old if new[k] > 1.1 * old[k] + 1e-12),
        "rate_probe": rate_probe(obj, params)
        if review["branches"][arm["start_index"]]["at_bound"]
        else [],
    }


def run() -> dict:
    """Audit only frozen fitting vectors. Never use any omitted forecasts."""
    root = pilot.ROOT / "support-audit"
    with _lock(root):
        cases, _, _ = pilot.intake()
        plan = sealed_read(retry.ROOT / "plan.json")
        frozen = sealed_read(retry.ROOT / "frozen.json")
        if (
            frozen["plan"] != plan["artifact_sha256"]
            or plan["code"] != retry.identity()
            or plan["source"] != retry.SOURCE
        ):
            raise ValueError("Changed retry plan")
        first = _fits(pilot.ROOT, retry.SOURCE)
        extra = _fits(retry.ROOT, frozen["artifact_sha256"])
        if set(first) != set(cases) or not extra.keys() <= first.keys():
            raise ValueError("Changed audit cohort")
        audit = sealed_write(
            root / "plan.json",
            {
                "protocol": "training-revision-support-1",
                "retry": frozen["artifact_sha256"],
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        digest = audit["artifact_sha256"]
        results = {
            key: checkpoint(
                root / "cases",
                key,
                content_hash([digest, key]),
                partial(_audit, inputs, first[key], extra.get(key)),
            )
            for key, (inputs, _, _) in cases.items()
        }
        return sealed_write(root / "summary.json", {"plan": digest, "results": results})


if __name__ == "__main__":
    print(run()["artifact_sha256"])
