"""Hold out all unexposed training interventions with the same input directions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import audit_cstr_hard_training_selection as replay

fitter = replay.original
ROOT = Path("output/cstr-hard-training-selection-grouped")


def input_groups(rows: dict, ids: list[str]) -> dict[str, list[str]]:
    """Group by which inputs go above or below their own initial levels."""
    groups: dict[str, list[str]] = {}
    for event in ids:
        changes = []
        for channel, values in sorted(rows[event]["supplied"].items()):
            array = np.asarray(values, dtype=float)
            tolerance = 1e-10 * max(1.0, abs(array[0]))
            up = np.max(array) - array[0] > tolerance
            down = array[0] - np.min(array) > tolerance
            if up or down:
                changes.append(channel + ("+" if up else "") + ("-" if down else ""))
        groups.setdefault(",".join(changes) or "constant", []).append(event)
    return groups


def run(root: Path, parent: Path, public: Path) -> dict:
    """Reuse the primary roster, fitting budget and metric with grouped exclusions."""
    with _lock(root):
        primary = sealed_read(parent / "plan.json")
        sources = {
            p.name: fitter._file_hash(p)
            for p in (
                Path(replay.__file__),
                Path(fitter.__file__),
                Path(fitter.engine.__file__),
                Path(fitter.discovery.__file__),
            )
        }
        if primary["sources"] != sources or any(
            fitter._file_hash(public / name) != value
            for name, value in primary["training_files"].items()
        ):
            raise ValueError("Primary training files or fitter source changed")
        rows = fitter.discovery.load_rows(public, "train")
        target, units = fitter.discovery.metadata(public)
        names = sorted(set(units) - {target})
        if sorted(rows) != primary["training_events"]:
            raise ValueError("Primary training inventory changed")
        unseen = sorted(set(rows) - set(primary["exposed_to_proposer"]))
        groups = input_groups(rows, unseen)
        plan = {
            "protocol": "group-unexposed-training-events-by-input-sign-1",
            "primary_plan": primary["artifact_sha256"],
            "source": fitter._file_hash(Path(__file__)),
            "groups": groups,
            "budget": primary["budget"],
            "rank": primary["rank"],
            "read_partitions": ["train"],
        }
        key = content_hash(plan)
        sealed_write(root / "plan.json", plan)
        results = {}
        for label, model in primary["models"].items():
            scores = {}
            for index, held in enumerate(groups.values()):

                def assess(model=model, held=held):
                    return replay._assess(model, names, target, rows, held)

                result = fitter.discovery.checkpoint(
                    root, f"group-{index}-{label}", key, assess
                )
                scores.update(result["events"])
            results[label] = replay._summary(scores, set(unseen))
        eligible = {k: v for k, v in results.items() if v["mean_nmse"] is not None}
        ranking = sorted(eligible, key=lambda k: (eligible[k]["mean_nmse"], k))
        summary = {"upstream": key, "models": results, "ranking": ranking}
        sealed_write(root / "summary.json", summary)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--parent", type=Path, default=replay.ROOT)
    parser.add_argument("--public", type=Path, default=fitter.PUBLIC)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.parent, args.public), indent=2))
