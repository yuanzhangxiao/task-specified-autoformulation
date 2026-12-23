"""Compare an already scored training audit to the prior sealed training replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import freeze
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import assess
from scripts.graph_release import locks
from scripts.protected_rehearsal import replication


def compare(item: dict, prior: dict, result: dict) -> dict:
    """Compare exact outputs and per-event scores, retaining individual misses."""
    stats = prior["stats"]["final"]
    names = item["binding"]["names"]
    ids_in_order = list(stats["events"])
    events = {r["event"]: r for r in result["events"]}
    curves = prior["curves"]["final"]
    if (
        prior["selection"] != item["binding"]["selection"]
        or prior["forecast_digest"] != result["prediction_receipts"]
        or item["panel"] != result["panel"]
        or item["panel"] != prior["panel"]
        or result["summary"]["mean"] != stats["nmse"]
        or len(curves) != len(events)
        or set(ids_in_order) != events.keys()
        or result["fallbacks"]
    ):
        raise ValueError("Unmatched model, event, receipt, panel or score")
    expected = prior["stats"]["final"]
    for e, values in events.items():
        if (
            values["per_target"]
            != {names[k]: v for k, v in expected["events"][e].items()}
            or values["nmse"] is None
        ):
            raise ValueError("An event or target error changed")
    count, samples = 0, 0
    # Forecast digest binds the original row order, while dictionaries in the
    # archived training assessment are sorted by key on serialization.
    for row, old in zip(result["events"], curves, strict=True):
        if {names[k]: v for k, v in old.items()} != row["predicted"]:
            raise ValueError("An issued trajectory changed")
        count += len(old)
        samples += sum(map(len, old.values()))
    review = result["diagnostics"]
    if expected["shapes"] != review["shapes"]:
        raise ValueError("An individual trajectory feature changed")
    old_pairs = set()
    for r in expected["contrasts"]["pairs"]:
        adjusted = r | {
            "driver": names[r["driver"]],
            "target": names[r["target"]],
            "changed_auxiliaries": sorted(names[x] for x in r["changed_auxiliaries"]),
        }
        old_pairs.add(content_hash(adjusted))
    pairs = review["contrasts"]["pairs"]
    if len(old_pairs) != len(pairs) or old_pairs != {content_hash(r) for r in pairs}:
        raise ValueError("An intervention comparison changed")
    return {
        "events": len(events),
        "targets": count,
        "samples": samples,
        "comparisons": len(pairs),
        "checks": sum(len(t["tests"]) for t in review["shapes"]),
    }


def verify(
    source: Path, method: Path, expected: str, results: Path, digest: str
) -> dict:
    """No assessment data are read for a non-training request."""
    summary = ids.read(results / "summary.json", digest)
    if summary["split"] != "train":
        raise ValueError("Only the training replay may be compared to training results")
    policy = freeze.load(method, expected)
    plan = ids.read(results / "plan.json", summary["plan"])
    if plan["method"] != expected or plan["split"] != "train":
        raise ValueError("Wrong method or evaluation split")
    old, cases = assess.read(source)
    roster = replication._collect(source / "run/connected")
    if (
        old["archive"] != policy["models"]
        or old["review"] != policy["registration"]
        or summary["scores"].keys() != cases.keys()
        or roster.keys() != cases.keys()
        or cases.keys() != policy["tasks"].keys()
        or summary["diagnostics"] != old["all"]["final"]
        or summary["panel_mean"] != old["grouped"]["means"]["final"]
    ):
        raise ValueError("Different archive, roster, aggregation or diagnostic counts")
    items = {}
    for name, ref in cases.items():
        tag = ref["public"]
        entry = ids.read(results / tag / "scores.json", summary["scores"][name])
        if (
            entry["plan"] != summary["plan"]
            or roster[name]["receipts"] != ref["forecast_digest"]
        ):
            raise ValueError("Mismatched numerical receipts")
        items[name] = compare(policy["tasks"][name], ref, entry["value"])
    return locks.plain(
        {
            "method": expected,
            "scores": digest,
            "reference": old[ids.DIGEST],
            "code": ids.sha(Path(__file__)),
            "variants": len(items),
            "exact": {
                k: sum(q[k] for q in items.values()) for k in next(iter(items.values()))
            },
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "method", "results", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--expect-method", required=True)
    parser.add_argument("--expect-summary", required=True)
    args = parser.parse_args()
    report = verify(
        args.source, args.method, args.expect_method, args.results, args.expect_summary
    )
    print(json.dumps(ids.write(args.out, report), indent=2))
