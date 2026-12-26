"""A training-only ranking of observation equations from two kinds of increments.

Project the feedback on held intervals before evaluating any input transform.
Projection coefficients never go to the optimizer. This ranks the existing set
and abstains when measurements cannot support the two separate calculations.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths.integrate import Data
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.stationary_control import control

from . import balance, study
from .coordinates import Link

PROTOCOL = ids.PROJECT / "docs/PHASE_C_BALANCE_SCREEN_PLAN.md"


@dataclass(frozen=True)
class Parts:
    held: np.ndarray
    moving: np.ndarray

    @classmethod
    def partition(cls, left: np.ndarray, right: np.ndarray, j: int):
        """Use adjacent intervals, excluding simultaneous changes elsewhere."""
        if left.shape != right.shape or left.ndim != 2 or not 0 <= j < len(left):
            raise ValueError("Need aligned interval endpoints")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("Invalid signal")
        changes = left != right
        number = changes.sum(axis=0)
        return cls(number == 0, (number == 1) & changes[j])


def regression(blocks: Parts, delta: np.ndarray, feedback: np.ndarray):
    """Estimate nonnegative feedback on the flat-input block alone."""
    if not blocks.held.any() or not blocks.moving.any():
        return None
    x = feedback[blocks.held]
    y = delta[blocks.held]
    if not np.isfinite(feedback).all() or not np.isfinite(delta).all() or not y.any():
        return None
    try:
        slope, _ = nnls(x, y)
    except RuntimeError:
        return None
    if not (np.isfinite(slope).all() and slope[0] > 0):
        return None
    resid = delta - feedback @ slope
    size = np.linalg.norm(delta[blocks.moving])
    scale = np.linalg.norm(y)
    if not (np.isfinite(resid).all() and 0 < size < np.inf and 0 < scale < np.inf):
        return None
    return (
        float((np.linalg.norm(resid[blocks.held]) / scale) ** 2),
        resid[blocks.moving],
        size,
    )


def profile(fitted, driving: np.ndarray) -> dict | None:
    """Fit just one signed coefficient to the remaining changes."""
    held, errors, size = fitted
    denom = driving @ driving
    if not (0 < denom < np.inf):
        return None
    gain = driving @ errors / denom
    if not np.isfinite(gain) or not gain:
        return None
    moving = float((np.linalg.norm(errors - gain * driving) / size) ** 2)
    if not np.isfinite([held, moving]).all():
        return None
    return {"held": held, "moving": moving, "worst": max(held, moving)}


def scores(blocks: Parts, data: Data, j: int, options: list[Link], stationary: float):
    """Minimize the worst relative increment error over the original grids."""
    y0, y1 = data.prior[0], data.reference[0]
    m = data.mesh.batch
    terms, changes, parts, grids = {}, {}, {}, {}
    total = 0
    best = {}
    for spec in options:
        try:
            control.Stationary(spec, stationary, data.mesh.domains[0])
        except ValueError:
            continue
        if spec.feedback not in terms:
            a, b, c = map(spec.terms, (y0, y1, stationary))
            terms[spec.feedback] = np.column_stack(
                [(t - (r + s) / 2) * m.delta for r, s, t in zip(a, b, c, strict=True)]
            )
        if spec.drive not in grids:
            grids[spec.drive] = [
                p for family, p in balance.grid(data, j) if family == spec.drive
            ]
        margins = (
            [float(v * spec.maximum) for v in np.geomspace(1.0e-6, 0.1, 6)]
            if spec.link == "odds"
            else [None]
        )
        for margin, p in product(margins, grids[spec.drive]):
            total += 1
            token = spec.link, spec.feedback, margin
            if token not in parts:
                cap = {} if margin is None else {"margin": margin}
                delta = spec.transform(y1, cap) - spec.transform(y0, cap)
                parts[token] = regression(blocks, delta, terms[spec.feedback])
            if parts[token] is None:
                continue
            shape = spec.drive, tuple(p.items())
            if shape not in changes:
                u0, u1 = m.left[j, blocks.moving], m.right[j, blocks.moving]
                changes[shape] = spec.change(u1, p) - spec.change(u0, p)
            error = profile(parts[token], changes[shape])
            if error is not None and (
                spec not in best or error["worst"] < best[spec]["worst"]
            ):
                best[spec] = error | {"margin": margin, "input": p}
    return best, total


def rank(case: study.Case, s: str, t: str, keys: list[str], *, clean: bool):
    """Keep original starts and budget. Compare with removing only link quotas."""
    b, data = case.brief, case.data
    raw, pooled_work = balance.shortlist(b, data, s, t)
    pool = [spec for _, spec, _ in raw]
    codes = [ids.content_hash(asdict(v)) for v in pool]
    if not keys or len(set(codes)) != len(codes) or codes[: len(keys)] != keys:
        raise ValueError("Roster differs from original choices")
    observed = control.detect(b, case.rows, clean=clean)["targets"][t]
    batch = data.mesh.batch
    j = b.u.index(s)
    blocks = Parts.partition(batch.left, batch.right, j)
    result = {}
    block_work = 0
    status = observed["status"]
    if status == "common_level":
        level = observed["levels"][0] / float(data.mesh.unit[0])
        result, block_work = scores(blocks, data, j, pool, level)
        if not result:
            status = "insufficient_increments"
    entries = [
        {
            "code": k,
            "spec": asdict(spec),
            "old": loss,
            "score": result.get(spec),
            "cost": spec.cost,
            "starts": ids.content_hash(seeds),
        }
        for k, (loss, spec, seeds) in zip(codes, raw, strict=True)
    ]
    pooled = sorted(entries, key=lambda r: (r["old"], r["cost"], r["code"]))
    separate = (
        sorted(
            entries,
            key=lambda r: (
                r["score"]["worst"] if r["score"] else np.inf,
                r["cost"],
                r["old"],
                r["code"],
            ),
        )
        if result
        else entries
    )
    return {
        "source": s,
        "target": t,
        "slots": len(keys),
        "original": codes,
        "pooled": [r["code"] for r in pooled],
        "separate": [r["code"] for r in separate],
        "held": int(blocks.held.sum()),
        "moving": int(blocks.moving.sum()),
        "excluded": int((~(blocks.held | blocks.moving)).sum()),
        "status": status,
        "work": {"pooled": pooled_work, "separate": block_work},
        "ledger": {r["code"]: r for r in entries},
    }


def task(case: study.Case, job: dict):
    selected = {}
    for _, option in sorted(job["options"].items()):
        if "readout" not in option or option["focus"] or option["start"] != 0:
            continue
        spec = Link.restore(case.brief, option["readout"])
        selected.setdefault((spec.source, spec.target), []).append(option["key"])
    return {
        "binding": case.binding,
        "groups": [
            rank(case, s, t, v, clean=True) for (s, t), v in sorted(selected.items())
        ],
    }


def run(base: Path, root: Path, folder: Path, public: str, training: str):
    """No validation artifacts, extra fits, challenge votes or private data."""
    with _lock(folder):
        cases = study.enroll(base, root, public)
        jobs = study.load_fits(root, cases, training, public)
        descriptor = {
            "script": ids.sha(Path(__file__)),
            "plan": ids.sha(PROTOCOL),
            "source": study.fingerprint((balance, control)),
            "training": training,
            "public": public,
        }
        plan = ids.write(folder / "plan.json", descriptor)[ids.DIGEST]
        items = {}
        for name, case in sorted(cases.items()):
            row = task(case, jobs[name][0])
            items[name] = ids.write(
                folder / "tasks" / name / "ranking.json",
                locks.plain(row | {"plan": plan}),
            )[ids.DIGEST]
            print(name[:6], "groups", len(row["groups"]), flush=True)
        return ids.write(folder / "manifest.json", {"plan": plan, "tasks": items})[
            ids.DIGEST
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "root", "folder"):
        parser.add_argument(field, type=Path)
    parser.add_argument("public")
    parser.add_argument("training")
    args = parser.parse_args()
    print(run(**vars(args)))
