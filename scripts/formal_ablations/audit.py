"""Independent arithmetic on the forecast and answer arrays, after commitment."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable
from math import fsum, isclose, isfinite, sqrt
from statistics import fmean

from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import issue, score

from . import cohort, design, evaluate

KEY = ids.DIGEST


def certificates(scored: str) -> tuple[dict, dict, dict]:
    """Verify both external receipts before accepting any performance table."""
    scored_doc = ids.read(cohort.DEST / "scored.json", scored)
    cohort._checked("score", scored_doc["arms"])
    training = cohort._read_cohort(cohort.DEST, scored_doc["training"])
    forecasts = ids.read(cohort.DEST / "issued.json", scored_doc["issued"])
    cohort._checked("issue", forecasts["arms"])
    if forecasts["training"] != training[KEY] or any(
        row["method"] != training["arms"][arm]["method"]
        for arm, row in forecasts["arms"].items()
    ):
        raise ValueError("Unmatched cohort")
    return training, forecasts, scored_doc


def load(arm: str, split: str, certs: tuple) -> tuple:
    """Verify score provenance. Read only scored results and issued records."""
    training, forecasts, scored_doc = certs
    registration = training["arms"][arm]
    expected = {"train": registration["train"], "val": scored_doc["arms"][arm]}[split]
    root = evaluate.ROOT / arm
    path = root / split
    digest = ids.read(path / "complete.json", expected)
    if (
        digest["method"] != registration["method"]
        or digest["split"] != split
        or digest["arm"] != arm
        or (
            split == "val"
            and any(digest[k] != v for k, v in forecasts["arms"][arm].items())
        )
    ):
        raise ValueError("Unmatched validation score")
    method = ids.read(root / "method/method.json", digest["method"])
    request = ids.read(path / "requests.json", digest["request"])
    predictions = ids.read(path / "issued/predictions.json", digest["predictions"])
    results = ids.read(path / "results/summary.json", digest["score"])
    plan = ids.read(path / "results/plan.json", results["plan"])
    reports = evaluate.read_scores(path, method, results)
    if (
        results["mean"] != digest["mean"]
        or results["split"] != split
        or digest["reports"] != content_hash(reports)
        or any(
            digest[k] != plan[k]
            for k in ("method", "split", "request", "outcomes", "predictions")
        )
        or any(results[k] != v for k, v in score.aggregate(reports).items())
    ):
        raise ValueError("Changed scorer, predictions or split")
    return method, request, predictions, results, reports, digest


def _assert_equal(a: float, b: float) -> float:
    if (
        not isfinite(a)
        or not isfinite(b)
        or not isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)
    ):
        raise ValueError(f"Independent arithmetic disagrees {a!r} versus {b!r}")
    return abs(a - b)


def scales(samples: list) -> dict:
    """Population SD of all training observations, including each initial value."""
    out = {}
    targets = samples[0]["targets"].keys()
    if any(row["targets"].keys() != targets for row in samples):
        raise ValueError("Incomplete training outputs")
    for name in targets:
        x = [v for row in samples for v in row["targets"][name]]
        mean = fmean(x)
        out[name] = (
            sqrt(fsum((v - mean) ** 2 for v in x) / len(x)) if max(x) > min(x) else 0.0
        )
    return out


def loss(estimate: list, actual: list, sd: float) -> tuple[float, float]:
    """Only post-initial samples count. Evaluate the error in physical units first."""
    if len(actual) != len(estimate) or len(actual) < 2 or not isfinite(sd) or sd <= 0:
        raise ValueError("Cannot validate this error")
    mse = fmean((x - y) ** 2 for x, y in zip(estimate[1:], actual[1:], strict=True))
    if not isfinite(mse):
        raise ValueError("Nonfinite trajectory error")
    return sqrt(mse), mse / (sd * sd)


def check_task(item: dict, result: dict, raw: list, truth: list, sd: dict) -> dict:
    names = item["binding"]["names"]
    errors = []
    targets = defaultdict(list)
    gaps = []
    size = 0
    if (
        sd.keys() != item["scales"].keys()
        or result["scales"] != item["scales"]
        or content_hash(raw) != result["prediction_receipts"]
        or result["panel"] != item["panel"]
    ):
        raise ValueError("Changed projection or training panel")
    for name in sd:
        _assert_equal(item["scales"][name], sd[name])
    for record, answer, row in zip(raw, truth, result["events"], strict=True):
        if "failed" in record or row["status"] != "forecast":
            raise ValueError("Incomplete comparison. Preserve the failed forecast.")
        raw_public = {names[k]: v for k, v in record["predicted"].items()}
        if (
            row["event"] != answer["event"]
            or row["predicted"] != raw_public
            or answer["targets"].keys() != sd.keys()
            or raw_public.keys() != sd.keys()
            or row["model"] != record["model"]
            or row["fallback"] != record["fallback"]
        ):
            raise ValueError("Mismatched target, provenance or event")
        per = []
        for key in sd:
            y = answer["targets"][key]
            size += len(y) - 1
            rmse, nmse = loss(raw_public[key], y, sd[key])
            _assert_equal(rmse, row["rmse"][key])
            gaps.append(_assert_equal(nmse, row["per_target"][key]))
            targets[key].append(nmse)
            per.append(nmse)
        errors.append(fmean(per))
        gaps.append(_assert_equal(errors[-1], row["nmse"]))
    for name, values in targets.items():
        gaps.append(_assert_equal(fmean(values), result["per_target"][name]))
    gaps.append(_assert_equal(fmean(errors), result["summary"]["mean"]))
    return {
        "losses": errors,
        "max_gap": max(gaps),
        "histories": len(errors) * len(sd),
        "post_initial_samples": size,
    }


def mean_by_group(pairs: Iterable[tuple[str, float]]) -> float:
    """All variants of the same training panel jointly receive a weight of one."""
    groups = defaultdict(list)
    for label, value in pairs:
        groups[label].append(value)
    return fmean(fmean(v) for v in groups.values())


def verify_one(arm: str, split: str, certs: tuple, training_sd: dict) -> dict:
    method, request, predictions, results, reports, digest = load(arm, split, certs)
    issue.validate(method, request, predictions)
    key = ids.read(evaluate.ROOT / arm / split / "outcomes.json", digest["outcomes"])
    if (
        key["request"] != request[KEY]
        or request["batch"] != evaluate.original(split, "request")["batch"]
        or key["answers"] != evaluate.original(split, "outcomes")["answers"]
    ):
        raise ValueError("Response or forecast input changed")
    totals = {}
    for name, report in reports.items():
        info = method["tasks"][name]
        tag = info["binding"]["public"]
        answers = key["answers"][tag]
        if any(
            a["slot"] != b["slot"]
            for a, b in zip(request["batch"][tag], answers, strict=True)
        ):
            raise ValueError("Unmatched answer")
        totals[name] = check_task(
            info, report, predictions["predictions"][tag], answers, training_sd[tag]
        )
    values = [(reports[k]["panel"], fmean(v["losses"])) for k, v in totals.items()]
    events = [e for t in totals.values() for e in t["losses"]]
    gaps = [
        _assert_equal(fmean(v for _, v in values), results["mean"]),
        _assert_equal(mean_by_group(values), results["panel_mean"]),
        _assert_equal(fmean(events), results["event_summary"]["mean"]),
        _assert_equal(max(events), results["event_summary"]["worst"]),
    ]
    return {
        "events": len(events),
        "panels": len({k for k, _ in values}),
        "histories": sum(t["histories"] for t in totals.values()),
        "scored_samples": sum(t["post_initial_samples"] for t in totals.values()),
        "max_nmse_gap": max(gaps + [t["max_gap"] for t in totals.values()]),
        "original": digest[KEY],
    }


def verify(scored: str) -> dict:
    certs = certificates(scored)
    training_sd = {
        k: scales(v)
        for k, v in evaluate.original("train", "outcomes")["answers"].items()
    }
    proof = {"scored": scored, "implementation": design.sources("audit")}
    root = design.OUTPUT / "qa" / "arithmetic"
    rows = {}
    for arm in evaluate.policies():
        results = {s: verify_one(arm, s, certs, training_sd) for s in ("train", "val")}
        row = ids.write(
            root / arm / "verified.json", proof | {"condition": arm, "splits": results}
        )
        rows[arm] = row[KEY]
        print(arm, max(v["max_nmse_gap"] for v in results.values()), flush=True)
    return ids.write(root / "verified.json", proof | {"arms": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", required=True)
    print(verify(parser.parse_args().scored)[KEY])
