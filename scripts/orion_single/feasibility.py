"""Post-score fitting-only witness from the historical calibration. Never a forecast."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_continuation import change
from scripts.orion_cycles import model
from scripts.orion_grouped import cold
from scripts.orion_identify import measure, solve

from . import panel, train


def retained(rows, parent, calibration, pooled):
    """Reexpress and project once, with no adjustment from omitted outcomes."""
    data, info = solve.context(rows, parent)
    evidence = info[-1]
    transported = change.seed("v4", calibration, info[2], info[3], evidence["decay"])
    p = transported["start"]
    judge = model.search.Judge(data)
    base = measure.fitting(parent, rows, judge.sim)
    candidate = solve.certify(
        judge,
        info,
        "diagnostic",
        {
            "point": p,
            "strength": 0.0,
            "horizon": 1.0,
            "source_weight": 0.0,
            "evaluations": 0,
            "fitted": [],
            "converged": False,
            "rollout_loss": judge.sim.loss(p),
        },
    )
    record = {
        "clipped": transported["projected"],
        "decay_shift": transported["decay_shift"],
        "fit": base,
        "base_common": panel.rescale(base["nmse"], base["output_sd"], pooled)[
            "common_nmse"
        ],
    }
    if "failure" in candidate:
        return record | {"failure": candidate["failure"]}
    ref = measure.fitting(candidate["model"], rows, judge.sim)
    delta = min(base[k] - ref[k] for k in ("nmse", "dop853_nmse", "coarse_nmse"))
    return record | {
        "projected": ref,
        "witness_common": panel.rescale(ref["nmse"], ref["output_sd"], pooled)[
            "common_nmse"
        ],
        "better_loss": delta > 1.0e-5,
        "better_risk": base["risk"] - ref["risk"] > 1.0e-5,
    }


def run(public, root, v4):
    """Require the previously frozen single-event ledger and score report."""
    cold.separate(root, [v4, public])
    score = sealed_read(root / "scores.json")
    forecast = sealed_read(root / "forecasts.json")
    key, work, read = train.read(public, root)
    if score["forecasts"] != forecast["artifact_sha256"] or forecast["fit"] != key:
        raise ValueError("Mismatched forecast or fit")
    raw = release.packet(public)[1]
    original = cold.read(v4 / public.name / "full/fits", raw, "v4")
    parent = original["model"]
    if not all(
        row["full_calibration"]["model"] == parent["artifact_sha256"]
        for row in score["events"].values()
    ):
        raise ValueError("Different historical calibration")
    dest = root / "feasibility"
    with _lock(dest):
        stamp = locks.pin(
            dest,
            {"scores": score["artifact_sha256"], "calibration": original["receipt"]},
            {
                "source": content_hash(Path(__file__).read_text()),
                "panel": panel.identity(),
            },
        )
        items = {}
        for idx, subset in work.items():
            item = read[idx].get("model", read[idx])
            if "failure" in item:
                items[idx] = {"unavailable": item["failure"]}
                continue
            items[idx] = locks.stage(
                dest,
                idx,
                content_hash([stamp, idx]),
                lambda rows=subset, m=item: retained(
                    rows, m, parent, score["common_output_sd"]
                ),
            )
            print(
                idx,
                items[idx].get("base_common"),
                items[idx].get("witness_common"),
                flush=True,
            )
        return sealed_write(dest / "report.json", {"plan": stamp, "items": items})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "root", "v4"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    print(run(args.public, args.root, args.v4)["artifact_sha256"])
