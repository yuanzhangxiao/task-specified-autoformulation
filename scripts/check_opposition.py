"""Audit every final response iterate, including failures of the fitting grid."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.opposing_response.study import (
    _lock,
    field,
    identity,
    locks,
    old,
    parents,
    proposal,
    replay,
    sealed_read,
    sealed_write,
)


def audit(events, p):
    """Does independent fine integration recover a better fit at fixed coefficients?"""
    p = np.asarray(p)
    if np.any(~np.isfinite(p)) or np.any(p < field.LOW) or np.any(p > field.HIGH):
        raise ValueError("Out-of-domain endpoint")
    events_out = []
    for e in events:
        curve, gap, factor = field.checked(e, p)
        fine = replay.piecewise(
            e.t,
            e.u,
            [0.0, p[10], p[11], e.y[0]],
            lambda z, w: field.field(z, float(w[0]), p),
        )
        other = float(np.max(abs(curve - fine[1:])))
        if other > 1.0e-4:
            raise ArithmeticError("Unresolved at fixed endpoint")
        events_out.append(
            {
                "factor": factor,
                "gap": gap,
                "independent": other,
                "coarse": float(
                    np.max(abs(curve[:, -1] - field.replay(e, p, 2)[:, -1]))
                ),
                "nmse": float(np.mean((curve[:, -1] - e.y[1:]) ** 2)),
            }
        )
    return {"events": events_out, "mean": fmean(v["nmse"] for v in events_out)}


def run(root, source, paths):
    if any(
        q.resolve().is_relative_to(root.resolve())
        or root.resolve().is_relative_to(q.resolve())
        for q in (source, *paths)
    ):
        raise ValueError("Overlapping roots")
    frozen = sealed_read(source / "decisions.json")
    original = sealed_read(source / "plan.json")
    manifest = parents.manifest(paths)
    if (
        original["config"]["public"] != manifest
        or original["code"] != identity()
        or frozen["plan"] != original["artifact_sha256"]
    ):
        raise ValueError("Training data or code changed")
    with _lock(root):
        pin = locks.pin(
            root,
            {"decisions": frozen["artifact_sha256"]},
            {"base": identity(), "check": content_hash(Path(__file__).read_text())},
        )
        records = {}
        for p in paths:
            for fold, info in sorted(manifest[p.name].items()):
                label = p.name + "/" + fold
                rows = parents.complement(p, info)[1]
                model = sealed_read(source / label / "result.json")["value"]
                if content_hash(model) != frozen["records"][label]:
                    raise ValueError("Changed decision")
                data = old.phase._oriented(old.prepare(rows)[-1])[0]
                parent = model["trials"]["parent"]["model"]
                token = content_hash([original["artifact_sha256"], label, rows, parent])
                values = {}
                for arm, steps in model["work"].items():
                    key = f"{arm}-{len(proposal.fit.PATH)}"
                    receipt = sealed_read(source / label / (key + ".json"))
                    stage = receipt["value"]
                    if (
                        receipt["plan"] != content_hash([token, key])
                        or stage["mix"] != 1
                        or {k: v for k, v in stage.items() if k != "point"} != steps[-1]
                    ):
                        raise ValueError("Training stage changed")

                    def verify(records=data, point=stage["point"]):
                        return audit(records, point)

                    stats = locks.stage(
                        root / label, arm, content_hash([pin, receipt]), verify
                    )
                    values[arm] = {
                        "unresolved_before": arm in model["failures"],
                        "lower_loss": stats["mean"] < parent["training_nmse"],
                        "nmse": stats["mean"],
                        "coarse_gap": max(v["coarse"] for v in stats["events"]),
                        "dop_gap": max(v["independent"] for v in stats["events"]),
                    }
                records[label] = values
        if records.keys() != frozen["records"].keys():
            raise ValueError("Missing audit")
        return sealed_write(
            root / "verification.json", {"plan": pin, "records": records}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("paths", type=Path, nargs="+")
    opts = parser.parse_args()
    print(run(opts.root, opts.source, opts.paths)["artifact_sha256"])
