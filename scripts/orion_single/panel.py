"""Bind signed v4 forecasts before comparisons on public training events."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean, median
from types import SimpleNamespace

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.orion_cycles import model
from scripts.orion_feedback.data import prepare
from scripts.orion_grouped import cold
from scripts.orion_grouped import panel as upstream
from scripts.orion_identify import measure, solve
from scripts.orion_identify import run as prior

from . import train

ARMS = ("single", "event", "group", "full_calibration")


def identity():
    """No numerical changes to the original v4 constructor."""
    dependencies = (
        Path(__file__),
        Path(measure.__file__),
        Path(replay.__file__),
        Path(upstream.__file__),
    )
    return content_hash(
        [train.identity(), prior.identity(), [p.read_text() for p in dependencies]]
    )


def issue(item, request):
    """No revised or retrospective model is eligible for prediction here."""
    result = {"request": content_hash(request)}
    fitted = item.get("model", item)
    if "failure" in fitted:
        return result | {"failure": fitted["failure"]}
    try:
        return result | {"waveform": model.predict(fitted, request)}
    except (ValueError, ArithmeticError) as error:
        return result | {"failure": str(error)}


def lock_predictions(a):
    """On score and verify, require the entire existing prediction seal."""
    stamp, work, items = train.read(a.public, a.root)
    given = {r["trajectory_id"]: inputs(r) for r in release.packet(a.public)[1]}
    if given.keys() != items.keys():
        raise ValueError("Training events changed")
    forecast = {
        "fit": stamp,
        "source": identity(),
        "records": {k: issue(items[k], q) for k, q in given.items()},
    }
    receipt = upstream._record(a.root / "forecasts.json", forecast, a.stage == "issue")
    return receipt, work, items


def controls(a):
    """Read the stable historical endpoints after sealing new predictions."""
    paths = SimpleNamespace(
        public=a.public,
        root=a.controls,
        v4=a.v4,
        grouped=a.grouped,
        segments=a.segments,
    )
    earlier, jobs, ledger = prior.verified(paths)
    curves = sealed_read(a.controls / "forecasts.json")
    archive = sealed_read(a.controls / "reports/scores.json")
    if curves["artifact_sha256"] != archive["forecasts"]:
        raise ValueError("Historical forecast ledger changed")
    result = {"event": {}, "group": {}}
    for tag, (meta, _, parent) in jobs.items():
        if parent != ledger[tag][1]["original"] or meta["receipt"] is None:
            raise ValueError("Not the original stable model")
        if tag == "full":
            result["full_calibration"] = parent
            continue
        mode, part = tag.split("/")
        for key in meta["omit"]:
            slot = curves["records"][tag][key]
            if key in result[mode]:
                raise ValueError("Duplicated control")
            result[mode][key] = (
                part,
                parent,
                slot["request"],
                slot["values"]["original"],
            )
    return result, content_hash([earlier, curves["artifact_sha256"]])


def rescale(loss, sd, pooled):
    """The common denominator is descriptive only. No new fitting is allowed."""
    if not np.isfinite([loss, sd, pooled]).all() or min(sd, pooled) <= 0 or loss < 0:
        raise ValueError("Invalid scales or event loss")
    return {
        "subset_nmse": loss,
        "common_nmse": loss * (sd / pooled) ** 2,
        "mse": loss * sd**2,
    }


def observation(item, row, waveform, pooled):
    m = item.get("model", item)
    q = inputs(row)
    if waveform["request"] != content_hash(q) or issue(item, q) != waveform:
        raise ValueError("Forecast changed")
    if "failure" in waveform:
        return {"failure": waveform["failure"]}
    curve = waveform["waveform"][m["target"]]
    metrics = measure.evaluate(m, row, curve)
    sd = m["scales"]["output"]
    squared = rescale(metrics.pop("nmse"), sd, pooled)
    return {
        **metrics,
        **squared,
        "model": m["artifact_sha256"],
        "fitting_sd": sd,
        "training_nmse": m["training_nmse"],
        "risk": m["optimizer"]["selection"]["risk"],
        "converged": m["converged"],
    }


def assess(row, single, forecast, baseline, scale):
    """Check both archived predictions exactly. The full curve is in-sample."""
    q = inputs(row)
    k = row["trajectory_id"]
    values = {"single": observation(single, row, forecast, scale)}
    for mode in ("event", "group"):
        part, parent, stamp, saved = baseline[mode][k]
        request = issue(parent, q)
        actual = (
            {"failure": request["failure"]}
            if "failure" in request
            else {"curve": request["waveform"][parent["target"]]}
        )
        if request["request"] != stamp or saved != actual:
            raise ValueError("Historical event prediction changed")
        values[mode] = observation(parent, row, request, scale) | {"assignment": part}
    m = baseline["full_calibration"]
    values["full_calibration"] = observation(m, row, issue(m, q), scale)
    return values


def audit(a, record, rows):
    """Check each training fit and all scored curves, including numerical replay."""
    key, work, items = record
    previous, digest = controls(a)
    full = previous["full_calibration"]
    sd = prepare(rows)[2]["output"]
    if sd != full["scales"]["output"]:
        raise ValueError("Mismatched full calibration")
    results = {}
    reports = {}
    for r in rows:
        idx = r["trajectory_id"]
        bound = content_hash([key["artifact_sha256"], digest, idx])
        saved = key["records"][idx]
        qualified = items[idx]
        endpoint = qualified.get("model", qualified)

        def compute(
            row=r, item=qualified, issued=saved, model_=endpoint, subset=work[idx]
        ):
            value = {"scores": assess(row, item, issued, previous, sd)}
            if "failure" not in model_:
                data, _ = solve.context(subset, model_)
                judge = model.search.Judge(data)
                p = [model_["parameters"][n] for n in model.NAMES]
                if (
                    judge.assess(p) != model_["optimizer"]["selection"]
                    or judge.certify(p) != model_["audit"]
                ):
                    raise ValueError("Unverified single-event model")
                value["fit"] = measure.fitting(model_, subset, judge.sim)
                value["evaluations"] = item["evaluations"]
            return value

        directory = a.root / "audit"
        if a.stage == "score":
            directory.mkdir(parents=True, exist_ok=True)
            value = locks.stage(directory, idx, bound, compute)
        else:
            value = upstream._record(
                directory / (idx + ".json"), {"plan": bound, "value": compute()}, False
            )["value"]
        results[idx] = value["scores"]
        reports[idx] = content_hash(value)
        print(idx, "checked", flush=True)
    summary = {
        "forecasts": key["artifact_sha256"],
        "controls": digest,
        "common_output_sd": sd,
        "aggregate": aggregate(results),
        "events": results,
        "reports": reports,
    }
    return upstream._record(a.root / "scores.json", summary, a.stage == "score")


def aggregate(results):
    """Report coverage, and avoid promoting partial averages."""
    metrics = {}
    for name in ARMS:
        good = [r[name] for r in results.values() if "failure" not in r[name]]
        stats = {"covered": len(good), "expected": len(results)}
        if len(good) == len(results) and good:
            for metric in ("common_nmse", "subset_nmse", "mse"):
                values = [x[metric] for x in good]
                stats[metric] = {
                    "mean": fmean(values),
                    "median": median(values),
                    "worst": max(values),
                }
            stats["dop853_gap_sd"] = max(x["dop853_gap_sd"] for x in good)
        metrics[name] = stats
    return metrics


def run(a):
    cold.separate(a.root, [a.public])
    if a.stage != "issue":
        sources = [a.controls, a.v4, a.grouped, a.segments]
        if None in sources:
            raise ValueError("Expected prior control paths after forecast freeze")
        cold.separate(a.root, sources)
    with _lock(a.root):
        record = lock_predictions(a)
        if a.stage == "issue":
            return record[0]
        return audit(a, record, release.packet(a.public)[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("issue", "score", "verify"))
    for k in ("public", "root", "v4", "controls", "grouped", "segments"):
        p.add_argument("--" + k, type=Path, required=k in ("public", "root"))
    args = p.parse_args()
    print(args.stage, run(args)["artifact_sha256"])
