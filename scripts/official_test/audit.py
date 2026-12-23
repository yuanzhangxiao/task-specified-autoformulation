"""Rebuild held-out metrics from the sealed arrays with Orion's separate reductions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from autoformalism.fitting.public_fitting import _lock
from scripts import orion_freeze_audit as train
from scripts import orion_validation_audit as independent
from scripts.formal_evaluation import freeze
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.orion_freeze_audit import check, digest
from scripts.orion_grouped.cold import separate

from . import custody
from .equations import FORECAST, registered


def preflight(root: Path, training: Path, pins: dict) -> dict:
    """Authenticate requests, starts and forecasts before reading any answers."""
    method = freeze.load(root / "method", pins["method"])
    public = independent._read(root / "intake/public/requests.json", pins["request"])
    issued = independent._read(root / "issued/predictions.json", pins["predictions"])
    check(
        public.keys() == {"batch", "method", "split"}
        and public["split"] == "test"
        and public["method"] == pins["method"],
        "Wrong forecast requests",
    )
    check(
        issued.keys() == {"method", "request", "predictions"}
        and issued["request"] == pins["request"]
        and issued["method"] == pins["method"],
        "Unlinked batch",
    )
    tasks, manifest = method["tasks"], method["manifest"]["tasks"]
    packets = train.inputs(training)
    tags = {x["binding"]["public"] for x in tasks.values()}
    check(
        tasks.keys() == packets.keys() == manifest.keys()
        and len(tags) == len(tasks) == pins["variants"]
        and tags == issued["predictions"].keys() == public["batch"].keys(),
        "Incomplete roster",
    )
    contexts = {}
    with ZipFile(root / "method/MODELS.zip") as models:
        check(
            len(set(models.namelist())) == len(models.namelist())
            and train.sealed(models, "manifest.json") == method["manifest"],
            "Changed model archive",
        )
        for name, item in tasks.items():
            tag = item["binding"]["public"]
            check(len(tag) == 64 and set(tag) <= set("0123456789abcdef"), "Invalid tag")
            sd = independent._check_training(item, packets[name])
            starts = independent._routes(item, manifest[name], models)
            batch = public["batch"][tag]
            preds = issued["predictions"][tag]
            check(len(batch) == len(preds) > 0, "Incomplete forecasts")
            measured = [
                independent._issued(
                    item,
                    starts,
                    independent._design(item["binding"], slot, i),
                    forecast,
                )
                for i, (slot, forecast) in enumerate(zip(batch, preds, strict=True))
            ]
            contexts[name] = item, sd, batch, preds, measured
    return contexts


def _observations(folder: Path, contexts: dict, pins: dict) -> dict:
    """Rejoin each answer to its public slot and compare with the pre-issue source."""
    intake = ids.read(folder / "commitments.json", pins["intake"])
    check(
        all(intake[k] == pins[k] for k in intake.keys() & pins.keys())
        and custody._resume(folder, pins["plan"]) == intake,
        "Intake differs",
    )
    ids.read(folder / "plan.json", pins["plan"])
    private = independent._read(folder / "private/outcomes.json", pins["outcomes"])
    check(
        private.keys() == {"request", "answers"}
        and private["request"] == pins["request"]
        and private["answers"].keys()
        == {c[0]["binding"]["public"] for c in contexts.values()},
        "Wrong answer key",
    )
    histories = samples = events = 0
    for name, (item, _, batch, _, _) in contexts.items():
        rows = independent._restore(
            batch, private["answers"][item["binding"]["public"]]
        )
        src = folder / "private/source" / f"{name}.json"
        independent._read(src, digest({"rows": rows}))
        for row in rows:
            count = len(row["targets"])
            samples += count * (len(row["time"]) - 1)
            histories += count
            events += 1
    check(
        (events, histories, samples)
        == (pins["events"], pins["histories"], pins["scored_samples"]),
        "Incorrect scoring denominator",
    )
    return private["answers"]


def audit(root: Path, training: Path, out: Path, expected: str) -> dict:
    """Repeat each numerical reduction without invoking the official scorer."""
    separate(
        out, [training, *(root / d for d in ("intake", "issued", "method", "results"))]
    )
    pins = registered()
    contexts = preflight(root, training, pins)
    answers = _observations(root / "intake", contexts, pins)
    plan = digest(
        {k: pins[k] for k in ("split", "request", "method", "predictions", "outcomes")}
    )
    independent._read(root / "results/plan.json", plan)
    ref = independent._read(root / "results/summary.json", expected)
    scores = ref.pop("scores")
    check(
        ref.pop("plan") == plan
        and ref.pop("split") == "test"
        and scores.keys() == contexts.keys(),
        "Different plan or task list",
    )
    code = {
        q.name: ids.sha(q)
        for q in map(Path, (__file__, independent.__file__, train.__file__))
    }
    with _lock(out):
        key = ids.write(
            out / "plan.json",
            {
                "code": code,
                "forecast": FORECAST,
                "intake": pins["intake"],
                "summary": expected,
            },
        )[ids.DIGEST]
        cases = {}
        for name, context in contexts.items():
            tag = context[0]["binding"]["public"]
            args = (context, answers[tag])
            rebuilt = locks.stage(out, tag, key, lambda a=args: independent._report(*a))
            cases[name] = independent._verify(
                rebuilt,
                *args,
                plan,
                scores[name],
                root / "results" / tag / "scores.json",
            )
        summary = independent._aggregate(cases)
        check(digest(summary) == digest(ref), "Aggregate mismatch")
        q = independent._qualifications(cases)
        check(
            (
                q["forecast_histories"],
                summary["panels"],
                summary["fallbacks"],
                summary["event_summary"]["failed"],
            )
            == (pins["histories"], pins["panels"], pins["fallbacks"], pins["failures"]),
            "Coverage differs",
        )
        return ids.write(
            out / "summary.json",
            {
                "plan": key,
                "summary": summary,
                "qualifications": q,
                "verified_scores": scores,
                "scored_samples": pins["scored_samples"],
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "training", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--expect-summary", required=True)
    a = parser.parse_args()
    report = audit(a.root, a.training, a.out, a.expect_summary)
    print(
        json.dumps(
            {
                "audit": report[ids.DIGEST],
                "samples": report["scored_samples"],
                "verified": len(report["verified_scores"]),
                "mean": report["summary"]["mean"],
                **report["qualifications"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
