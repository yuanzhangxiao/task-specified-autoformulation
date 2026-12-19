"""Descriptive intervention contrasts for frozen, noiseless training forecasts.

A bound applies to identical predictions for this output. Extending it to
every equation omitting the source requires shared preparation, no other
distinguishing information and unique deterministic solutions. An input-use
label describes ongoing equations and need not cover the initializer.
"""

from itertools import combinations

import numpy as np

from autoformalism.research.trajectory_function_fitting import _rows
from autoformalism.search.topology_compatibility import CompleteTrajectory


def _ranges(values: np.ndarray, index: int) -> dict | None:
    """Enclose forecast differences among slots with the same claim label."""
    if not len(values):
        return None
    low, high = values.min(axis=0), values.max(axis=0)
    return {
        "count": len(values),
        "min": float(low[index]),
        "max": float(high[index]),
        "low": low.tolist(),
        "high": high.tolist(),
    }


def _contrast(
    left: CompleteTrajectory, right: CompleteTrajectory, source: str
) -> dict | None:
    """Match exact starts, fixed quantities, grids and all other input histories."""
    if (
        left.time != right.time
        or left.covariates != right.covariates
        or any(left.targets[k][0] != y[0] for k, y in right.targets.items())
        or left.inputs[source] == right.inputs[source]
        or any(left.inputs[k] != x for k, x in right.inputs.items() if k != source)
    ):
        return None
    onset = next(
        i
        for i, (a, b) in enumerate(
            zip(left.inputs[source], right.inputs[source], strict=True)
        )
        if a != b
    )
    changed = sorted(
        k for k, x in right.auxiliaries.items() if left.auxiliaries[k] != x
    )
    preceding_max = {
        k: float(
            np.max(abs(np.subtract(y[:onset], left.targets[k][:onset])), initial=0)
        )
        for k, y in right.targets.items()
    }
    return {
        "source": source,
        "pair": [left.trajectory_id, right.trajectory_id],
        "onset": left.time[onset] - left.time[0],
        "isolated": not changed,
        "differing_auxiliaries": changed,
        "preceding_max": preceding_max,
        "preceding_targets": sorted(k for k, v in preceding_max.items() if v > 0),
    }


def audit(rows: list[dict], pred: dict) -> list[dict]:
    """Keep the strongest post-initial contrast per claim, output and isolation.

    Use only after the predictions have been frozen. This audit never adds
    observations to the likelihood. Times are elapsed from the start. Onset
    means the first sampled input difference. Differences are right minus left.
    Isolation refers only to the supplied design. Earlier target differences
    are recorded separately at their actual precision, without thresholding.
    The triangle bound is conditional on equal predicted values even when the
    contrast is confounded or a no-use prediction actually differs.
    """
    events = _rows(rows, "train")
    targets, claims = pred["targets"], pred["claims"]
    truth = np.asarray([x["truth"] for x in pred["rows"]])
    forecasts = pred["predictions"]
    if (
        not targets
        or set(targets) != set(events[0].targets)
        or len(set(targets)) != len(targets)
        or not len(forecasts)
        or truth.shape != (len(forecasts), len(claims))
        or (claims and truth.dtype != bool)
        or any(len(f) != len(events) for f in forecasts)
    ):
        raise ValueError("Unaligned forecasts, labels or targets")
    arrays = [np.asarray([f[i] for f in forecasts], float) for i in range(len(events))]
    for row, x in zip(events, arrays, strict=True):
        if (
            x.shape != (len(forecasts), len(row.time), len(targets))
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid forecast array")
    order = sorted(range(len(events)), key=lambda j: events[j].trajectory_id)
    found = {}
    for ci, claim in enumerate(claims):
        if claim["kind"] != "input" or claim["source"] not in events[0].inputs:
            continue
        use = truth[:, ci]
        for a, b in combinations(order, 2):
            left, right = events[a], events[b]
            match = _contrast(left, right, claim["source"])
            if match is None:
                continue
            for ti, target in enumerate(targets):
                key = (ci, ti, match["isolated"])
                gap = np.subtract(right.targets[target], left.targets[target])
                if not np.isfinite(gap).all():
                    raise ValueError("Nonfinite contrast")
                j = 1 + int(np.argmax(abs(gap[1:])))
                previous = found.get(key)
                count = 1
                if previous is not None:
                    previous["count"] += 1
                    count = previous["count"]
                    if abs(previous["observed"]) >= abs(gap[j]):
                        continue
                delta = arrays[b][:, :, ti] - arrays[a][:, :, ti]
                if not np.isfinite(delta).all():
                    raise ValueError("Nonfinite contrast")
                time = np.subtract(left.time, left.time[0])
                found[key] = match | {
                    "claim_index": ci,
                    "target": target,
                    "count": count,
                    "observed": float(gap[j]),
                    "elapsed": float(time[j]),
                    "bound": float(abs(gap[j]) / 2),
                    "with": _ranges(delta[use], j),
                    "without": _ranges(delta[~use], j),
                    "without_identical": bool((delta[~use] == 0).all())
                    if (~use).any()
                    else None,
                    "time": time.tolist(),
                    "difference": gap.tolist(),
                }
    return [found[k] for k in sorted(found)]
