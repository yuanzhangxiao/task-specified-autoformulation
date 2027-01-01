"""Whole-contrast projection for loss, sensitivities and independent diagnosis."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import fsum

import numpy as np

from .evidence import Evidence, Pair


def _key(r: dict, stop: int) -> tuple:
    signals = r["inputs"] | r["auxiliaries"]
    return (
        tuple(r["time"][:stop]),
        tuple(r["targets"][k][0] for k in sorted(r["targets"])),
        tuple(sorted(r["covariates"].items())),
        tuple(tuple(signals[k][:stop]) for k in sorted(signals)),
    )


def _distinct(ev: Evidence, pairs: list[Pair]) -> list[tuple]:
    entries = []
    for w in pairs:
        a, b = sorted(_key(ev.t.rows[v], w.stop) for v in (w.a, w.b))
        entries.append((w.target, a, b))
    return entries


class Responses:
    """Apply exactly the same linear map to residuals and their derivatives.

    Each output receives equal total weight, then each distinct pair of input
    designs, then each replicate pair. Overlapping pairs are never iid trials.
    """

    def __init__(self, ev: Evidence, pairs: list[Pair]):
        if not pairs or any(not w.sources or w.stop < 2 for w in pairs):
            raise ValueError("Need distinguishable training contrasts")
        self.ev = ev
        self.pairs = tuple(pairs)
        self.keys = _distinct(ev, pairs)
        count = Counter(self.keys)
        designs = Counter(k[0] for k in count)
        t = ev.t
        sizes = t.data.mesh.batch.sizes
        origin = np.r_[0, sizes.cumsum()]
        self.shape = t.data.reference.shape
        items = []
        for w, k in zip(pairs, self.keys, strict=True):
            n = w.stop - 1
            if n > min(sizes[w.a], sizes[w.b]):
                raise ValueError("Pair exceeds observed support")
            i = t.brief.y.index(w.target)
            weight = 1 / (len(designs) * designs[w.target] * count[k] * n)
            items.extend(
                (i, int(origin[w.a]) + j, int(origin[w.b]) + j, weight)
                for j in range(n)
            )
        self.output, self.a, self.b = (
            np.array([v[i] for v in items], dtype=np.intp) for i in range(3)
        )
        self.scale = np.sqrt([v[3] for v in items])
        if not np.isclose(self.scale @ self.scale, 1.0):
            raise ArithmeticError("Contrast weights do not sum to one")

    def apply(self, x: np.ndarray):
        """Use post-start samples in target SD units and any trailing dimensions."""
        if x.shape[:2] != self.shape:
            raise ValueError("Wrong number of samples or targets")
        delta = x[self.output, self.a] - x[self.output, self.b]
        return self.scale.reshape((-1,) + (1,) * (x.ndim - 2)) * delta

    def grouped(self, x: np.ndarray):
        """Rows by design for sensitivity checks. Keep replicates together."""
        offset = 0
        batches = defaultdict(list)
        for w, k in zip(self.pairs, self.keys, strict=True):
            stop = offset + w.stop - 1
            batches[k].extend(range(offset, stop))
            offset = stop
        if offset != len(x):
            raise ValueError("Wrong projected dimension")
        return [x[v] for v in batches.values()]

    def summary(self, predicted: np.ndarray) -> dict:
        """Describe the contrast. A nonzero answer need not be a good one."""
        d = self.ev.t.data
        if predicted.shape != d.reference.shape or not np.isfinite(predicted).all():
            raise ValueError("Invalid predicted trajectory")
        pred = predicted * d.mesh.weight[:, None]
        obs = d.reference * d.mesh.weight[:, None]
        ref = self.apply(obs)
        res = self.apply(pred - obs)
        energy = float(ref @ ref)
        if not energy > 0:
            raise ArithmeticError("No observed contrast")
        rows = []
        index = 0
        for w in self.pairs:
            j = slice(index, index + w.stop - 1)
            index += w.stop - 1

            def raw(x, part=j):
                return (
                    x[self.output[part], self.a[part]]
                    - x[self.output[part], self.b[part]]
                )

            y, h = raw(obs), raw(pred)
            peak = int(abs(y).argmax())
            jmax = int(abs(h).argmax())
            times = self.ev.t.rows[w.a]["time"][1 : w.stop]
            amp, top = float(y[peak]), float(h[jmax])
            threshold = 2 * self.ev.radius[w.target] / self.ev.scales[w.target]
            visible = abs(top) > threshold
            rows.append(
                {
                    "output": w.target,
                    "left": w.a,
                    "right": w.b,
                    "stop": w.stop,
                    "sources": list(w.sources),
                    "visible": visible,
                    "peak": amp,
                    "predicted_peak": top,
                    "observed_time": float(times[peak]),
                    "predicted_time": float(times[jmax]) if visible else None,
                    "at_observed_peak": float(h[peak]),
                    "signed_amplitude_ratio": top / amp,
                    "same_direction": bool(visible and h[peak] * amp > 0),
                    "time_error": float(abs(times[peak] - times[jmax]))
                    if visible
                    else None,
                    "rmse_sd": float(np.sqrt(np.mean((h - y) ** 2))),
                    "energy_recovered": float(1 - ((h - y) @ (h - y)) / (y @ y)),
                }
            )
        return {
            "pairs": rows,
            "design_pairs": len(set(self.keys)),
            "visible": sum(v["visible"] for v in rows),
            "energy": energy,
            "mean_sq_error": float(res @ res),
            "energy_recovered": 1 - float(res @ res) / energy,
            "abs_nmse": float(difference(self.ev, pred - obs)),
        }


def difference(ev: Evidence, delta: np.ndarray) -> float:
    """Equal events and outputs on the observed clock only."""
    sizes = ev.t.data.mesh.batch.sizes
    pieces = np.split(delta, sizes.cumsum()[:-1], axis=1)
    return fsum(float(np.mean(a * a)) for a in pieces) / len(pieces)
