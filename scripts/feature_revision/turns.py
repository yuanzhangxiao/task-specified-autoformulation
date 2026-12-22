"""Check whether the selected earlier swing hid another, already matching swing."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from autoformalism.research.double_peak import MIN_GAP, pair
from autoformalism.research.fitting_features import _floor

from . import features


def _options(w, floor):
    """Keep every eligible predecessor of the same unique principal peak."""
    primary = pair(w, floor)
    if primary is None:
        return []
    last = primary["minutes"][-1]
    peaks = find_peaks(w, prominence=floor)[0]
    choices = []
    for k in peaks[peaks < last]:
        first = int(k)
        dip = first + int(np.argmin(w[first:last]))
        change = float(w[first] - w[dip])
        if min(dip - first, last - dip) >= MIN_GAP and change >= floor:
            choices.append((change, first, dip, last))
    choices.sort(reverse=True)
    if not choices or list(choices[0][1:]) != primary["minutes"]:
        raise ValueError("Different primary pattern")
    return choices


def inspect(time, measured, simulated, sd: float, checks: dict) -> dict:
    """Hold the observed reference, tolerances and measured-clock tests fixed.

    This sensitivity analysis only changes which simulated predecessor can match.
    A nondominant match may coexist with an extra, unexplained turn.
    """
    t, obs, pred = [np.asarray(q, float) for q in (time, measured, simulated)]
    floor = _floor(t, obs, sd)
    output = {}
    for mode, sign in (("high", 1), ("low", -1)):
        family = mode + "_pattern"
        if mode + "_turn1" not in checks:
            continue
        strict = all(checks[k]["ok"] for k in features.KINDS[family])
        a = [checks[f"{mode}_turn{i}"] for i in (1, 2, 3)]
        times = [q["observed"] for q in a]
        measured_pass = all(
            checks[mode + "_swing_" + s]["ok"] for s in ("first", "second")
        )
        series = sign * pred
        choices = []
        for h, j, k, m in _options(series, floor):
            moments = [float(t[i]) for i in (j, k, m)]
            time_ok = all(
                abs(q["observed"] - x) <= q["tolerance"]
                for q, x in zip(a, moments, strict=True)
            )
            amplitudes = [h, float(series[m] - series[k])]
            depth_ok = all(
                0.5 * actual <= value <= 2.0 * actual
                for s, value in zip(("first", "second"), amplitudes, strict=True)
                for actual in (checks[mode + "_own_" + s]["observed"],)
            )
            choices.append(
                {
                    "times": moments,
                    "depths": amplitudes,
                    "match": bool(time_ok and depth_ok and measured_pass),
                }
            )
        if bool(choices and choices[0]["match"]) != strict:
            raise ValueError("Inconsistent strict pattern")
        output[family] = {
            "observed_times": times,
            "choices": choices,
            "strongest": strict,
            "any": any(c["match"] for c in choices),
        }
    return output


def complete(scored: dict, *, any_predecessor: bool = False) -> set[tuple]:
    """Return successful features under the original or alternative correspondence."""
    qualified = features._passed(scored)[0]
    if any_predecessor:
        for z in scored["shapes"]:
            for kind, pattern in z["patterns"].items():
                if pattern["any"]:
                    qualified.add((z["row"], z["output"], kind))
    return qualified
