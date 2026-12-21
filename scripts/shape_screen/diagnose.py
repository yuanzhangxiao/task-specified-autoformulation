"""Training-only ranking of reachable equation changes at one fixed graph."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

import numpy as np

from scripts.forecast_all.score import _scales

from . import choice, flow


def arrays(signals: list[dict], targets: list[str]) -> list[np.ndarray]:
    return [np.asarray([v[k] for k in targets]).T for v in signals]


def gap(a, b, sd) -> float:
    """Max absolute discrepancy in training SDs over every knot and output."""
    return max(float(np.max(abs(x - y) / sd)) for x, y in zip(a, b, strict=True))


def _mse(a, b, sd):
    return float(
        np.mean(
            [np.mean(((x[1:] - y[1:]) / sd) ** 2) for x, y in zip(a, b, strict=True)]
        )
    )


def bound(law: flow.Law, expected, obs, sd):
    """Compare the diagnostic discretization with the original registered forecast."""
    table = []
    prior = None
    for parts in (1, 2, 4, 8, 16, 32, 64):
        try:
            pred, _, _ = flow.simulate(law, parts, theta=np.zeros(len(law.free)))
            step = gap(pred, prior, sd) if prior is not None else None
            error = gap(pred, expected, sd)
            value = _mse(pred, obs, sd)
            if not np.isfinite(value + error + (step or 0.0)):
                raise ArithmeticError("unstable grid")
        except ArithmeticError:
            table.append({"parts": parts, "failure": "unstable grid"})
            prior = None
            continue
        table.append(
            {"parts": parts, "parent_gap": error, "step_gap": step, "mean": value}
        )
        if step is not None and step <= 1e-5 and error <= 1e-3:
            return table, parts
        prior = pred
    return table, None


def _weight(matrix, sd):
    blocks = []
    for a in matrix:
        _, ny, n = a.shape
        block = a[1:] / (sd[None, :, None] * np.sqrt(ny * (len(a) - 1)))
        blocks.append(block.reshape(ny * (len(a) - 1), n))
    return np.vstack(blocks)


def _panel(law, parts, obs, sd, floor):
    curves, j, _, detail = flow.sensitivities(law, parts)
    predicted, levels, _ = flow.simulate(law, parts, theta=np.zeros(len(law.free)))
    if gap(curves, predicted, sd) > 1e-8:
        raise ValueError("Reference trajectory changed during differentiation")
    errors = [(v - p)[:, :, None] for v, p in zip(obs, predicted, strict=True)]
    r = _weight(errors, sd).ravel()
    sizes = tuple((len(v) - 1) * len(sd) for v in obs)
    return (
        flow.slots(law, levels),
        choice.Panel(r, sizes, _weight(j, sd), floor),
        predicted,
        detail,
    )


def _one(law, index, scales, parts, sd, panel, predicted):
    curves, j, cut, detail = flow.sensitivities(law, parts, index, scales)
    if gap(curves, predicted, sd) > 1e-8:
        raise ValueError("Probe did not reproduce the starting model")
    columns = _weight(j, sd)
    result = panel.site(columns[:, :cut], columns[:, cut:])
    return {
        "response": detail,
        "simple": cut,
        "extra": columns.shape[1] - cut,
        "scores": {k: v.tolist() for k, v in result.items()},
    }


def rank(
    law, parts: int, obs, sd, floor: float = choice.FLOOR, save: Callable | None = None
):
    """The same comparison sees all locations and all post-start outputs."""
    scales, panel, pred, detail = _panel(law, parts, obs, sd, floor)
    sites = {}
    info = []
    for i, port in enumerate(law.ports):
        names = [k for k in port.sources if k in scales]
        item = {**asdict(port), "varying": names}
        if not names:
            item["skipped"] = "no varying driver"
        else:

            def calculate(i=i):
                return _one(law, i, scales, parts, sd, panel, pred)

            out = save(parts, i, calculate) if save else calculate()
            sites[port.name] = out["scores"]
            item.update({k: out[k] for k in ("simple", "extra", "response")})
        info.append(item)
    return choice.decide(panel.base(), sites, panel.floor) | {
        "parts": parts,
        "free": len(law.free),
        "coefficients": detail,
        "ports": info,
    }


def assessment(law, rows, reference, save=None):
    """Screen on two resolutions. Disagreement results in an explicit deferral."""
    target = law.targets
    sd = np.array([_scales(rows)[k] for k in target])
    if not np.all(np.isfinite(sd) & (sd > 0)) or len(rows) < 3:
        return {
            "action": "defer",
            "reason": "insufficient varying training outputs or events",
        }
    obs = arrays([v["targets"] for v in rows], target)
    expected = arrays(reference, target)
    table, parts = bound(law, expected, obs, sd)
    info = {
        "grid": table,
        "outputs": target,
        "events": len(rows),
        "original": _mse(obs, expected, sd),
    }
    if not parts:
        return {
            **info,
            "action": "defer",
            "reason": "numerical reproduction unresolved",
        }
    step = max(table[-1]["parent_gap"], table[-1]["step_gap"])
    # Convert parent-scale discrepancies into a conservative resolution floor
    # for the loss. This does not certify unseen dynamics or trial sensitivities.
    floor = step * (2 * np.sqrt(info["original"]) + step)
    scores = []
    for n in (parts // 2, parts):
        try:
            scores.append(rank(law, n, obs, sd, float(floor), save))
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            return {**info, "action": "defer", "reason": str(exc), "parts": n}
    info["screens"] = scores
    old, new = scores
    if any(old[k] != new[k] for k in ("action", "locations")):
        return {**info, "action": "defer", "reason": "decision changes with resolution"}
    return {**info, "action": new["action"], "locations": new["locations"]}
