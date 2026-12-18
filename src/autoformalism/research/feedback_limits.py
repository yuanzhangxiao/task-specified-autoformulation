"""Frozen training windows and limits shared by search and independent replay."""

from __future__ import annotations

import numpy as np

from autoformalism.research.feature_refit import _square
from autoformalism.research.fit_contrasts import _checked_replay
from autoformalism.research.fit_protection import ROUND_OFF
from autoformalism.research.staged_fit_search import Search


class Limits:
    """Use the observed phases and the same signed error convention on both grids.

    Every loss is in squared training SD units. Guard a fitted extreme separately
    from the value at the observed extreme so a displaced peak cannot escape.
    """

    def __init__(self, engine: Search, evidence: dict, curves: list[dict]):
        self.engine = engine
        self.events = {}
        self.regions = []
        cursor = 0
        for row in engine.rows:
            self.events[row.trajectory_id] = slice(cursor, cursor + len(row.time))
            cursor += len(row.time)
        sel = evidence["selection"]
        if not sel or evidence["status"] != "selected":
            raise ValueError("Missing selected training window")
        self.focus = engine.names.index(sel["target"])
        self.scale = engine.scale[self.focus]
        self.window = self._slices(sel, sel["lo"], sel["hi"])
        self.unit = sel["rmse"] / self.scale
        if not np.isfinite(self.unit) or self.unit <= 0:
            raise ValueError("Invalid selected error")
        for entry in evidence["pairs"]:
            pair = entry["pair"]
            a, b = self._slices(pair, pair["start"])
            primary = engine.names.index(pair["target"])
            peak = int(np.argmax(abs(engine.obs[primary, a] - engine.obs[primary, b])))
            for j, name in enumerate(engine.names):
                channel = entry["channels"][name]
                key = "/".join(
                    (pair["driver"], pair["on"], pair["off"], pair["target"], name)
                )
                phases = {
                    k: slice(v["lo"] - pair["start"], v["hi"] - pair["start"])
                    for k, v in channel["phases"].items()
                }
                if j != primary:
                    phases["primary_peak"] = slice(peak, peak + 1)
                truth = (engine.obs[j, a] - engine.obs[j, b]) / engine.scale[j]
                self.regions.append((key, j, a, b, truth, phases))
        initial = self.errors(curves)
        if not np.isclose(_square(self.objective(initial))[0], 1.0, rtol=1e-8):
            raise ValueError("Window differs from the locked replay")
        self.base = {k: v[0] for k, v in self.losses(initial).items()}

    def _slices(
        self, pair: dict, lo: int, hi: int | None = None
    ) -> tuple[slice, slice]:
        x, y = (self.events[pair[k]] for k in ("on", "off"))
        n = x.stop - x.start
        if hi is None:
            hi = n
        if x == y or y.stop - y.start != n or not 0 <= lo < hi <= n:
            raise ValueError("Invalid event comparison")
        return slice(x.start + lo, x.start + hi), slice(y.start + lo, y.start + hi)

    def errors(self, curves: list[dict]) -> np.ndarray:
        e = self.engine
        records = _checked_replay(e.rows, curves, e.scales)
        predicted = np.concatenate(
            [np.stack([r["predicted"][k] for k in e.names]) for r in records], axis=1
        )
        return ((predicted - e.obs) / e.scale[:, None])[..., None]

    def objective(self, errors: np.ndarray) -> np.ndarray:
        """Return residuals and optional tangents relative to the incumbent RMSE."""
        a, b = self.window
        return (errors[self.focus, a] - errors[self.focus, b]) / self.unit

    def losses(self, errors: np.ndarray) -> dict[str, np.ndarray]:
        """Measure every event and target plus each pair's frozen landmarks."""
        out = {}
        for event, window in self.events.items():
            for j, name in enumerate(self.engine.names):
                out[f"level/{event}/{name}"] = _square(errors[j, window][1:])
        for key, j, a, b, truth, phases in self.regions:
            diff = errors[j, a] - errors[j, b]
            out[key + "/waveform"] = _square(diff)
            for label, region in phases.items():
                out[key + "/" + label] = _square(diff[region])
            predicted = diff[:, 0] + truth
            index = int(np.argmax(abs(predicted)))
            amplitude = diff[index : index + 1].copy() * np.sign(predicted[index])
            amplitude[0, 0] = abs(predicted[index]) - np.max(abs(truth))
            out[key + "/amplitude"] = _square(amplitude)
        return out

    def guards(self, errors: np.ndarray) -> tuple[np.ndarray, ...]:
        """Reserve half the numerical allowance for finer-grid roundoff."""
        out = []
        for name, loss in self.losses(errors).items():
            slack = -loss
            slack[0] += self.base[name] + ROUND_OFF / 2
            out.append(slack / max(self.base[name], 1e-6))
        return tuple(out)

    def compare(self, curves: list[dict]) -> dict:
        errors = self.errors(curves)
        ratio = float(np.sqrt(_square(self.objective(errors))[0]))
        checks = {}
        for name, loss in self.losses(errors).items():
            delta = float(loss[0] - self.base[name])
            checks[name] = {
                "before": float(self.base[name]),
                "after": float(loss[0]),
                "increase": delta,
            }
        return {
            "window_rmse": float(ratio * self.unit * self.scale),
            "fraction": ratio,
            "violations": sorted(
                k for k, v in checks.items() if v["increase"] > ROUND_OFF
            ),
            "near_limit": sorted(
                k for k, v in checks.items() if -ROUND_OFF <= v["increase"] <= ROUND_OFF
            ),
            "checks": checks,
        }
