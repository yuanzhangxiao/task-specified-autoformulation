"""Score only the complete, externally released forecast roster. No selection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.scratch_transfer import recount as old
from scripts.scratch_transfer import registry
from scripts.scratch_transfer import statistics as standard

from . import enrollment, statistics


def _case(
    panel: Path,
    folder: Path,
    system: str,
    item: dict,
    reference: dict,
    records: dict,
    methods: dict,
):
    registry.packet_identity(panel, item)
    packet, _ = registry.public_paths(panel, item)
    request = old._locked(panel / item["schedules"], item["sha256"]["schedules"])
    if request["packet"] != packet.name:
        raise ValueError("Unmatched request")
    batch = old._factorial(request["batch"])
    task = p.read(packet / "task.json")["value"]
    domains = {
        c["name"]: c["domain"] for c in task["channels"] if c["role"] == "targets"
    }
    scales = standard.variance(p.read(packet / "train.json")["value"]["rows"])
    if (
        set(reference["targets"]) != set(scales)
        or set(domains) != set(scales)
        or set(reference["training_variance"]) != set(scales)
        or any(
            not math.isclose(value, reference["training_variance"][k], rel_tol=1e-11)
            for k, value in scales.items()
        )
        or any(len(x) != len(batch) for x in reference["targets"].values())
    ):
        raise ValueError("Different reference or normalization")
    actual = {
        s: {
            "time": q["time"],
            "targets": {k: v[int(s)] for k, v in reference["targets"].items()},
        }
        for s, q in batch.items()
    }
    scores = {}
    for arm in enrollment.registered():
        r = records[system, arm]
        path = folder / system / arm / "forecasts.json"
        if r["path"] != path.relative_to(folder).as_posix():
            raise ValueError("Wrong forecast address")
        predictions = old._locked(path, r["sha256"])
        if predictions["questions"] != ids.content_hash(request):
            raise ValueError("Different schedule commitment")
        guesses = old._forecast(predictions, batch, domains, methods[arm])
        scores[arm] = standard.score(scales, actual, guesses)
    for name in statistics.HYBRID[3:]:
        for label, base in zip(
            statistics.labels(name), statistics.labels("library"), strict=True
        ):
            if not methods[label]["changed"] and scores[label] != scores[base]:
                raise ValueError("Unequal score at an unchanged point")
    return scores


def run(
    panel: Path,
    root: Path,
    evidence_pin: str,
    issued_pin: str,
    reference: Path,
    truth_pin: str,
) -> dict:
    evidence = ids.read(root / "analysis/training.json", evidence_pin)
    folder = root / "issued"
    trained = p.load(root / "training/lock.json", evidence["training"])
    lock = old._locked(folder / "lock.json", issued_pin)
    submitted = p.load(folder / "submission.json")
    if (
        lock != submitted["submission"]
        or submitted["training"] != evidence["training"]
        or lock["version"] != 1
        or lock["arms"] != enrollment.registered()
        or trained["manifest"] != lock["manifest_sha256"]
        or trained["arms"] != lock["arms"]
    ):
        raise ValueError("Unmatched training and issuance")
    items = registry.cases(panel, trained["manifest"])
    rows = {(v["id"], v["arm"]): v for v in lock["records"]}
    if (
        len(rows) != len(lock["records"])
        or any("failure" in r for r in rows.values())
        or set(rows) != {(k, a) for k in items for a in lock["arms"]}
    ):
        raise ValueError("Incomplete comparison. Disclose failures separately.")
    truth = old._locked(reference, truth_pin)["systems"]
    if set(truth) != set(items) or set(evidence["cases"]) != set(items):
        raise ValueError("Different evaluation roster")
    families = {k: v["family"] for k, v in truth.items()}
    cells = {
        k: _case(panel, folder, k, item, truth[k], rows, evidence["cases"][k])
        for k, item in items.items()
    }
    summary = statistics.summarize(cells, families)
    payload = {
        "inputs": {"assigned": evidence_pin, "issued": issued_pin, "truth": truth_pin},
        "cases": cells,
        "families": families,
        "summary": summary,
        "transitions": old.check_training(items, evidence["cases"], cells),
    }
    seal = ids.write(root / "analysis/recount.json", payload)[ids.DIGEST]
    return {
        "recount": seal,
        "systems": len(items),
        "models": len(rows),
        "mean_nmse": {k: v["mean"] for k, v in summary["arms"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("panel", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("evidence")
    parser.add_argument("issued")
    parser.add_argument("reference", type=Path)
    parser.add_argument("truth")
    a = parser.parse_args()
    print(
        json.dumps(
            run(a.panel, a.root, a.evidence, a.issued, a.reference, a.truth),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
