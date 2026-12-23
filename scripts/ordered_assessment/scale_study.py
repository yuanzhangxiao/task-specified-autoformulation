"""Fresh repeated-data assessment of response-prior uncertainty only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import bank, metrics, scale, simulate, storage


def block(cfg, start):
    """A batch contains all classes. Reveal the oracle scale only for scoring."""
    d = simulate.design("matched")
    m = scale.Robust.prepare(d)
    base, *models = bank.equations(d, "broad")
    data = []
    for truth, mat in enumerate((base, *models)):
        rng = storage.stream(cfg, "scale", truth, start)
        coeff = rng.normal(size=(cfg["batch"], mat.shape[1]))
        c = base.shape[1]
        signal = coeff[:, c:] @ mat[:, c:].T
        noise = rng.normal(size=(len(coeff), len(mat)))
        data.append((coeff[:, :c] @ base.T + noise, signal))
    fixed, query = (np.vstack(v) for v in zip(*data, strict=True))
    output = {}
    for key, s in cfg["generators"].items():
        measurements = fixed + s * query
        result = m.infer(measurements, cfg)
        result["oracle"] = m.oracle(measurements, s)
        output[key] = {
            k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result.items()
        }
    return output


def evaluate(y, chosen, p=None):
    covered = scale.INSIDE[chosen - 1, y]
    n = scale.SIZES[chosen - 1]
    return {
        "excluded": metrics.rate(~covered),
        "narrow": metrics.rate(n < 3),
        "err_narrow": metrics.rate(~covered, n < 3),
        "singleton": metrics.rate(n == 1),
        "err_single": metrics.rate(~covered, n == 1),
        "size": float(np.mean(n)),
        "point": metrics.probs(y, p, storage.settings()) if p is not None else None,
        "removed_by_class": {
            label: metrics.rate(~covered, y == i)
            for i, label in enumerate(bank.CLASSES)
        },
    }


def aggregate(rows, cfg):
    y = np.tile(np.repeat(np.arange(3), cfg["batch"]), len(rows))
    summary = {}
    for name in cfg["generators"]:

        def array(k, name=name):
            return (
                np.vstack([r[name][k] for r in rows])
                if k in {"lower", "upper", "oracle", "unit", "mixture"}
                else np.concatenate([r[name][k] for r in rows])
            )

        low, high = array("lower"), array("upper")
        if (
            low.shape != (len(y), 7)
            or not np.isfinite(low).all()
            or not np.isfinite(high).all()
            or (low > high + 1e-11).any()
            or not np.array_equal(scale.choose(low, cfg["coverage"]), array("robust"))
        ):
            raise ValueError("Broken probability envelope")
        rec = {
            "robust": evaluate(y, array("robust")),
            "mean_width": dict(
                zip(
                    bank.CLASSES,
                    (high - low).mean(axis=0)[[0, 1, 3]].tolist(),
                    strict=True,
                )
            ),
            "precision": float(array("numerical_gap").max()),
            "minimal": metrics.rate(array("minimal")),
            "max_intervals": max(r[name]["intervals"] for r in rows),
        }
        for k in ("unit", "mixture", "oracle"):
            p = array(k)
            if (
                k != "oracle"
                or cfg["min_sd"] <= cfg["generators"][name] <= cfg["max_sd"]
            ):
                subset = p @ scale.INSIDE.T
                if np.any(low - 1e-10 > subset) or np.any(high + 1e-10 < subset):
                    raise ValueError("Enclosure misses a member")
            rec[k] = evaluate(y, scale.point_set(p, cfg["coverage"]), p)
        summary[name] = rec
    return summary


def trials(root, plan, cfg):
    if cfg["per_truth"] % cfg["batch"]:
        raise ValueError("Truncated prior study")
    return [
        locks.stage(root / "blocks", str(i), plan, lambda i=i: block(cfg, i))
        for i in range(0, cfg["per_truth"], cfg["batch"])
    ]


def run(root: Path, smoke: bool = False):
    cfg = scale.settings()
    if smoke:
        cfg.update(batch=2, per_truth=4)
    with _lock(root):
        pin = storage.bind(root, cfg, "metrics", "simulate", "scale", "scale_study")
        rows = trials(root, pin, cfg)
        summary = aggregate(rows, cfg)
        result = ids.write(
            root / "summary.json",
            {
                "plan": pin,
                "blocks": [content_hash(v) for v in rows],
                "results": summary,
                "smoke": smoke,
            },
        )
        return {"receipt": result[ids.DIGEST], "independent": 3 * cfg["per_truth"]}


def checked(root: Path, digest: str):
    r = ids.read(root / "summary.json", digest)
    plan = ids.read(root / "plan.json", r["plan"])
    cfg = scale.settings()
    if r["smoke"] or plan["config"]["options"] != cfg:
        raise ValueError("Not the registered scale study")
    rows = []
    for start, sha in zip(
        range(0, cfg["per_truth"], cfg["batch"]), r["blocks"], strict=True
    ):
        items = locks.stage(root / "blocks", str(start), r["plan"], _missing)
        if content_hash(items) != sha:
            raise ValueError("Scale experiment mismatch")
        rows.append(items)
    if aggregate(rows, cfg) != r["results"]:
        raise ValueError("Different probabilities")
    return r["results"]


def _missing():
    raise ValueError("Missing scale study block")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
