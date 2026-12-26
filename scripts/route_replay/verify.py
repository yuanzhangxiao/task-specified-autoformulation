"""Compare sealed forecast receipts and costs. Never read measured response curves."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import issue as numerical
from scripts.formal_tasks import forecast

from . import api, reference, study


def _check(data: dict, task, row: dict, public: dict, event: dict, prior: dict) -> str:
    """Reverse the name binding and check the same method and prediction exactly."""
    if (
        row["design"] != content_hash(public)
        or row["numerical_design"] != content_hash(event)
        or prior["design"] != row["numerical_design"]
    ):
        raise ValueError("Changed event order")
    targets = task.names("targets")
    ids.exact(row["predicted"], set(targets))
    domains = {k: task.domains[v] for k, v in data["names"].items() if v in targets}
    y = {k: row["predicted"][data["names"][k]] for k in domains}
    record = row | {"design": row["numerical_design"], "predicted": y}
    numerical._check(record, event, domains)
    if record["scientific_eligible"] is not (
        data["kind"] == "equation" and not record["fallback"]
    ):
        raise ValueError("Incorrect scientific eligibility")
    if "failed" in prior:
        if (
            data["historical_model"] is not None
            or data["historical_failure"]["exception"] != prior["failed"]
            or row["scientific_eligible"]
        ):
            raise ValueError("Unexplained change to an earlier failure")
        return "recovered"
    if data["historical_model"] is None:
        raise ValueError("Earlier forecast lacks its original model")
    reference.same_decision(record, prior)
    return "identical"


def _audit(
    folder: Path, item: dict, out: dict, requests: dict, old: dict, fit: dict
) -> dict:
    data, task = api._read(folder, item["reference"])
    if (
        out["package"] != data[ids.DIGEST]
        or out["request"] != requests[ids.DIGEST]
        or data["historical_model"] != fit["method"]
        or data["history"] != fit["fit"]
        or data["stage"] != "reference"
        or data["parent"] != item["parent"]
        or data["kind"] != item["kind"]
        or fit["n"] != len(out["indices"])
        or fit["request"] != requests[ids.DIGEST]
    ):
        raise ValueError("Wrong job or prediction membership")
    qs = requests["schedules"]
    encoded = forecast.requests(task, qs)
    counts = Counter()
    for row, q, event, prior in zip(
        out["predictions"], qs, encoded, old["predictions"], strict=True
    ):
        counts[_check(data, task, row, q, event, prior)] += 1
        counts["forecasts"] += 1
        counts["fallbacks"] += int(row["fallback"])
        counts["equation_auditable"] += int(row["scientific_eligible"])
    for step in data["budget"]["effort"].values():
        counts.update(step)
    return dict(counts)


def verify(root: Path, issued: str, pilot: Path, previous: str) -> dict:
    current = ids.read(root / "issued/manifest.json", issued)
    packages = ids.read(root / "reference/manifest.json", current["packages"])
    historical = ids.read(pilot / "issued/manifest.json", previous)
    stage = ids.read(pilot / "staging.json", current["staging"])
    if (
        current["stage"] != "reference"
        or historical["staging"] != current["staging"]
        or not current["tasks"].keys()
        == historical["tasks"].keys()
        == stage["tasks"].keys()
        == packages["tasks"].keys()
    ):
        raise ValueError("Unmatched forecast rosters")
    summary = {}
    totals = Counter()
    for k, v in current["tasks"].items():
        study.safe(k)
        design = stage["tasks"][k]
        fit = historical["tasks"][k]
        req = ids.read(pilot / "requests" / (k + ".json"), design["request"])
        old = ids.read(pilot / "issued" / k / "forecasts.json", fit["forecast"])
        fresh = ids.read(root / "issued" / k / "forecasts.json", v["forecast"])
        if (
            not fresh["indices"] == design["request_indices"] == v["request_indices"]
            or design["fit_indices"] != v["fit_indices"]
            or v["package"] != fresh["package"]
            or v["request"] != fresh["request"]
            or v["n"] != len(fresh["indices"])
        ):
            raise ValueError("Different subsets or request pin")
        record = _audit(
            root / "reference" / k, packages["tasks"][k], fresh, req, old, fit
        )
        totals.update(record)
        summary[k] = record
    return ids.write(
        root / "verification.json",
        {
            "issued": issued,
            "earlier": previous,
            "verifier": ids.sha(Path(__file__)),
            "totals": dict(totals),
            "tasks": summary,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pilot"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("issued", "previous"):
        parser.add_argument("--" + name, required=True)
    result = verify(**vars(parser.parse_args()))
    print(result[ids.DIGEST], result["totals"])
