"""Verify the alternative shortlist study and score previously issued forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.orion_grouped import cold

from . import evaluate, exploration, predict, schedules


def confirm(root: Path, training: dict, requests: dict, external: bool) -> dict:
    """Check every event and the input-only request used to predict it."""
    stamp = {
        "training": training["artifact_sha256"],
        "requests": content_hash(requests),
        "external": external,
    }
    pin = cold.check_plan(root, stamp, exploration.identity())
    forecast = sealed_read(root / "issued.json")
    if (
        forecast["plan"] != pin
        or set(forecast["curves"]) != set(requests)
        or any(forecast[k] != v for k, v in stamp.items())
    ):
        raise ValueError("Incomplete or incompatible issued panel")
    for k, schedule in requests.items():
        record = sealed_read(root / "events" / (content_hash(k) + ".json"))
        if (
            record["plan"] != content_hash([pin, training["model"], schedule])
            or record["value"] != forecast["curves"][k]
        ):
            raise ValueError("Unconfirmed alternative trajectory")
    return forecast


def verify(packet: Path, root: Path, public: Path, design: Path | None = None):
    training, config, rows = exploration.locked(packet, root)
    bank = predict.requests(config, rows, None)["full"]
    complete = confirm(public, training, bank, False)
    future = None
    if design is not None:
        plan = sealed_read(design / "schedules.json")
        if schedules.design(rows) != plan["schedules"]:
            raise ValueError("Different prospective panel")
        future = predict.requests(
            config, rows, [event["request"] for event in plan["schedules"]]
        )["full"]
    return training, rows, complete, future


def losses(truth: dict, curves: dict, scale: float) -> dict:
    if set(truth) != set(curves) or not truth:
        raise ValueError("Incomplete responses")
    return {k: evaluate.one(curves[k], np.asarray(v), scale) for k, v in truth.items()}


def run(
    packet: Path,
    fit: Path,
    issued: Path,
    root: Path,
    design: Path | None = None,
    future: Path | None = None,
    results: Path | None = None,
    primary: Path | None = None,
):
    """Validate predictions before loading any simulated outcomes."""
    if (
        bool(design) != bool(future)
        or (results and not future)
        or bool(results) != bool(primary)
    ):
        raise ValueError("Expected paired design and future forecast paths")
    cold.separate(
        root, [p for p in (packet, fit, issued, design, future, results, primary) if p]
    )
    training, rows, complete, requests = verify(packet, fit, issued, design)
    graph = training["model"]
    sd = graph["scales"]["output"]
    truth = {e["trajectory_id"]: e["targets"][graph["target"]] for e in rows}
    evidence = {
        "training": training["artifact_sha256"],
        "issued": complete["artifact_sha256"],
        "losses": losses(truth, complete["curves"], sd),
        "script": content_hash(Path(__file__).read_text()),
    }
    if future:
        panel = confirm(future, training, requests, True)
        evidence["prospective"] = panel["artifact_sha256"]
    all_data = sealed_write(root / "verified.json", evidence)
    if results is None:
        return all_data

    scores = sealed_read(results / "scores.json")
    source = sealed_read(design / "schedules.json")
    bank = source["schedules"]
    source_plan = sealed_read(primary / "plan.json")
    original = sealed_read(primary / "issued.json")
    scoring_plan = sealed_read(results / "plan.json")
    if (
        scores["plan"] != scoring_plan["artifact_sha256"]
        or scoring_plan["config"]["issued"] != original["artifact_sha256"]
        or original["plan"] != source_plan["artifact_sha256"]
        or source_plan["config"]["schedules"] != source["artifact_sha256"]
    ):
        raise ValueError("Unrelated prospectively issued forecasts")
    actual = scores["records"]
    if set(actual) != {str(i) for i in range(len(bank))} or any(
        actual[str(i)]["shape"] != item["shape"] for i, item in enumerate(bank)
    ):
        raise ValueError("Mismatched prospective responses")
    truth = {"request-" + k: v["target"] for k, v in actual.items()}
    table = losses(truth, panel["curves"], sd)
    return sealed_write(
        root / "external.json",
        {
            "verified": all_data["artifact_sha256"],
            "scoring": scores["artifact_sha256"],
            "losses": {k: table["request-" + k] for k in actual},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    for name in ("fit", "issued", "root", "design", "future", "results", "primary"):
        parser.add_argument(
            "--" + name, type=Path, required=name in ("fit", "issued", "root")
        )
    report = run(**vars(parser.parse_args()))
    print(report["artifact_sha256"])


if __name__ == "__main__":
    main()
