"""Can the existing glucose law recover after disposal is repaired?"""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.research import feature_refit as feature
from scripts import fit_cascade_disposal as study
from scripts import protect_double_peak as guard
from scripts import run_double_peak as f
from scripts.assess_multifeature_refit import _contrast_slacks
from scripts.recover_feature_refit import _roundoff

SOURCE = "ed8fadd6a7d2f3598b422e3fa3d949bde2a503b8fc91f422447321397c2c6742"
ROOT = study.ROOT / "glucose"
BLOCK = {"auto0a", "auto0b0", "auto0b1", "auto0b2", "auto0b3", "auto0r"}


def controls(mode: str) -> tuple[str, set[str]]:
    """Separate direct glucose calibration from changes to the shared lag."""
    policy = mode.removesuffix("_with_rate")
    if policy not in {"mean", "event", "tail"}:
        raise ValueError("Unknown objective")
    return policy, BLOCK | ({"autoM0r"} if policy != mode else set())


class Recovery(feature.FeatureSearch):
    """Keep all coefficients outside the active block fixed, with full feedback."""

    def __init__(self, job, params, base, current, reference, *, mode):
        data, _ = job
        e = study.model.engine(data, "add", 2)
        self.meals = reference.meals
        self.channel = e.names.index("I")
        self.glucose = e.names.index("Gp")
        old, now = [study.checks.error(panel, e.scales)[1] for panel in (base, current)]
        self.limits = [1.099 * min(old[k], now[k]) for k in e.names]
        self.mode, self.block = controls(mode)
        self.worst = worst_event(base, current, e.scales)
        baseline = {
            c["trajectory_id"]: study.checks.error([c], e.scales)[0] for c in base
        }
        if not set(e.keys) >= self.block or not all(
            e.free[e.keys.index(k)] for k in self.block
        ):
            raise ValueError("Unrecognized plasma glucose coordinates")
        e.free = np.array([k in self.block for k in e.keys])
        e.start = e.vector(params)
        high = np.full(len(e.keys), 15.0)
        low = -high
        for key in ("auto0r", "autoM0r"):
            rate = e.keys.index(key)
            low[rate], high[rate] = -5.0, np.log(np.sqrt(300.0) * 0.5)
        super().__init__(
            e,
            params,
            baseline,
            self.focus,
            low,
            high,
            extra=study.removals(study.prepare(*data, 100)),
            contrasts=reference.contrasts,
        )
        _roundoff(self)

    def focus(self, errors):
        """Give the largest regression or its final fifth one extra event of weight."""
        events = [errors[self.glucose, s][1:] for s in self.slices[: len(self.e.rows)]]
        if self.mode != "mean":
            selected = events[self.worst]
            window = (
                selected[-len(selected) // 5 :] if self.mode == "tail" else selected
            )
            events.append(window * np.sqrt(len(selected) / len(window)))
        return np.vstack(events)

    def evaluate(self, z, derivatives=False):
        err, feat, a = super().evaluate(z, derivatives)
        a[0] *= 10
        sd = self.e.scale[self.channel]
        guards = [
            a,
            guard.target_slacks(err, self.slices[: len(self.e.rows)], self.limits),
        ]
        for j, on, off, peak in self.contrasts:
            signal = (self.e.obs[j, on] - self.e.obs[j, off]) / self.e.scale[j]
            guards.extend(_contrast_slacks(err[j, on] - err[j, off], signal, peak))
        for m in self.meals:
            r = err[self.channel, m.section]
            guards.extend(m.guards(r, sd, True))
            guards.append(guard.reversal_slacks(m, r, sd))
        return err, feat, np.vstack(guards)


def worst_event(parent, current, scales):
    """Prioritize the largest absolute increase in per-event glucose loss."""
    deltas = []
    for old, new in zip(parent, current, strict=True):
        if (
            old["trajectory_id"] != new["trajectory_id"]
            or old["observed"] != new["observed"]
        ):
            raise ValueError("Mismatched reference")
        a, b = (study.checks.error([row], scales)[1]["Gp"] for row in (old, new))
        deltas.append(b - a)
    if not deltas or max(deltas) <= 0:
        raise ValueError("No regression to recover")
    return int(np.argmax(deltas))


def recover(job, params, base, current, reference, mode):
    """Search at two substeps. Score only after replay at eight and sixteen."""
    model = Recovery(job, params, base, current, reference, mode=mode)
    result = model.solve(params, limit=100)
    p = result["parameters"]
    result["free"] = sorted(model.block)
    result["focus"] = current[model.worst]["trajectory_id"]
    if p is None:
        return result
    if any(v != params[k] for k, v in p.items() if k not in model.block):
        raise ValueError("Coefficients outside recovery block changed")
    result["at_terminal"] = bool(result["success"] and p == result["terminal"])
    e = model.e
    e.set_resolution(16)
    values = e.model.run(e.records, e.vector(p))
    fresh = []
    for row, (out, _) in zip(base, values, strict=True):
        fresh.append(row | {"predicted": dict(zip(e.names, out.tolist(), strict=True))})
    best = {"parameters": p, "nmse": study.checks.error(fresh, e.scales)[1]["U"]}
    review = study.review(e, best, job[0][1], base, fresh, model.meals)
    for key in ("I", "U"):
        if (
            review.get("per_target", {}).get(key, np.inf)
            > 1.1 * study.checks.error(current, e.scales)[1][key]
        ):
            review["issues"].append(key + " regression")
    if not result["at_terminal"]:
        review["issues"].append("unsettled")
    # The consistency comparison here is against this new free rollout,
    # since changing Gp can also move I through the closed feedback loop.
    if "upstream_gap" in review:
        review["independent_replay_gap"] = review.pop("upstream_gap")
    return result | {"review": review}


def run(root: Path) -> dict:
    """Continue both retained fits with and without a tail-specific objective."""
    source = f.sealed_read(study.ROOT / "summary.json")
    if source["artifact_sha256"] != SOURCE or source["display_probe"] != "add":
        raise ValueError("Different cascade run")
    panels, jobs, _ = study.inputs()
    reference = f.setup(f.intake()[0])
    with f._lock(root):
        plan = f.sealed_write(
            root / "plan.json",
            {
                "source": SOURCE,
                "code": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (
                        Path(__file__),
                        Path(feature.__file__),
                        Path(guard.__file__),
                        Path(study.__file__),
                    )
                },
            },
        )
        results = {}
        for mode in (
            "mean",
            "event",
            "tail",
            "mean_with_rate",
            "event_with_rate",
            "tail_with_rate",
        ):
            panel = results[mode] = {}
            for name in study.STARTS:
                key = mode + "-" + name[-1]
                chosen = source["results"]["add"][name]["best"]["parameters"]
                current = source["display"]["Repaired " + name[-1]]
                shot = f.checkpoint(
                    root / "fits",
                    key,
                    f.content_hash([plan, key]),
                    partial(
                        recover,
                        jobs[name],
                        chosen,
                        panels[study.PARENT],
                        current,
                        reference,
                        mode,
                    ),
                )
                panel[name] = shot
                r = shot.get("review", {})
                print(
                    key, shot["stop"], r.get("per_target"), r.get("issues"), flush=True
                )
        agreement = {}
        for mode, panel in results.items():
            reviews = [attempt.get("review", {}) for attempt in panel.values()]
            if all(r.get("issues") == [] for r in reviews):
                a, b = sorted(r["nmse"] for r in reviews)
                agreement[mode] = {"ratio": b / a, "within_five_percent": b <= 1.05 * a}
        return f.sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "results": results,
                "agreement": agreement,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(run(parser.parse_args().root)["artifact_sha256"])
