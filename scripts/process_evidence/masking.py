"""Check the same search after masking prose and names on fixed roles."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import replay

from . import loss, proposals, study


def anonymous(b, rows, records, bound):
    """Retain only position, roles, numbers and previously determined types."""
    other, series = replay.rename(b, rows)
    data = integrate.Data.prepare(other, series)
    simple = {"triggers": bound["triggers"]}
    for mode in ("strict", "process"):
        simple[mode] = [
            {k: r[k] for k in ("source", "target", "kind")} for r in bound[mode]
        ]
    prior = {
        k: {
            "option": {"model": r["option"]["model"]},
            "result": {
                x: v for x, v in r["result"].items() if x in {"theta", "issues", "loss"}
            },
        }
        for k, r in records.items()
    }
    options, trace = proposals.nominate_all(other, data, series, prior, simple)
    pairs = loss.projections(other, series, simple["process"])
    return locks.plain({"options": options, "trace": trace, "contrasts": pairs})


def masked(base: Path, root: Path, response: str, training: str):
    cases = study.enroll(base, root, response)
    jobs = study.load_fits(root, cases, training, response)
    log = {}
    for k, case in cases.items():
        result = anonymous(case.brief, case.rows, case.records, case.bound)
        original = {field: jobs[k][0][field] for field in result}
        if result != original:
            errors = sorted(f for f in result if result[f] != original[f])
            raise ValueError(f"Masking changed {k} {errors}")
        log[k] = {
            "nominations": ids.content_hash(result),
            "attempts": len(result["options"]),
            "contrasts": len(result["contrasts"]),
        }
    return ids.write(
        root / "masking.json",
        {
            "training": training,
            "protocol": ids.sha(Path(__file__)),
            "aliases": ids.sha(Path(replay.__file__)),
            "tasks": log,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("response")
    p.add_argument("training")
    a = p.parse_args()
    print(masked(a.base, a.root, a.response, a.training))
