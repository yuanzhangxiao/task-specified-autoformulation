"""Score the complete committed batch. There is no fit or model choice here."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.forecast_all.score import error
from scripts.formal_tasks import observed
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.phase_c_run.metrics import summarize

from . import diagnostics, freeze, issue, requests
from . import identity as ids


def _restore(method: dict, public: dict, private: dict) -> dict:
    """Bind each target history to its exact request, including its public start."""
    ids.exact(private, {"request", "answers", ids.DIGEST})
    if (
        private["request"] != public[ids.DIGEST]
        or private["answers"].keys() != public["batch"].keys()
    ):
        raise ValueError("Outcomes for a different evaluation")
    panels = {}
    for name, item in method["tasks"].items():
        tag = item["binding"]["public"]
        rows = []
        for request, truth in zip(
            public["batch"][tag], private["answers"][tag], strict=True
        ):
            ids.exact(truth, {"slot", "event", "targets"})
            if truth["slot"] != request["slot"]:
                raise ValueError("Mismatched event")
            fields = {k: v for k, v in request["schedule"].items() if k != "initial"}
            rows.append(
                {**fields, "targets": truth["targets"], "trajectory_id": truth["event"]}
            )
        panels[name] = rows
    request, answers = requests.separate(method, public["split"], panels)
    if (
        content_hash(request) != public[ids.DIGEST]
        or content_hash(answers) != private[ids.DIGEST]
    ):
        raise ValueError("Changed initial condition or scoring roster")
    return panels


def _event(row: dict, record: dict, scales: dict, labels: dict) -> dict:
    if "failed" in record:
        return {
            "event": row["trajectory_id"],
            "status": "failed",
            "reason": record["failed"],
            "nmse": None,
            "fallback": False,
        }
    prediction = {labels[k]: series for k, series in record["predicted"].items()}
    metrics = error(
        row, {"status": "forecast", "predicted": prediction, "warnings": []}, scales
    )
    return {
        "event": row["trajectory_id"],
        "source": record.get("method", "revision"),
        "model": record["model"],
        "fallback": record["fallback"],
        "failure": record.get("failure"),
        "start_error": {k: v[0] - row["targets"][k][0] for k, v in prediction.items()},
        "paths": record["review"]["paths"],
        "scientific_conclusion": record["review"]["scientific_conclusion"],
        "predicted": prediction,
        **metrics,
    }


def _complete(values: list) -> float | None:
    return fmean(values) if values and None not in values else None


def task(item: dict, rows: list[dict], records: list[dict]) -> dict:
    """Equal event and output weights, with original-unit errors for each event."""
    scales = item["scales"]
    names = item["binding"]["names"]
    targets = [names[k] for k in sorted(names) if names[k] in scales]
    events = [_event(r, x, scales, names) for r, x in zip(rows, records, strict=True)]
    result = summarize(events)
    by_target = {
        y: _complete([s.get("per_target", {}).get(y) for s in events]) for y in targets
    }
    report = None
    reason = "missing_or_undefined_score"
    if result["mean"] is not None:
        try:
            info = diagnostics.measure(
                rows, [s["predicted"] for s in events], scales, targets
            )
        except ArithmeticError:
            reason = "nonfinite_diagnostic"
        else:
            report = {
                "nmse": result["mean"],
                "events": {s["event"]: s["per_target"] for s in events},
                **info,
            }
            reason = None
    return locks.plain(
        {
            "panel": item["panel"],
            "scales": scales,
            "per_target": by_target,
            "events": events,
            "summary": result,
            "diagnostics": report,
            "diagnostics_unavailable": reason,
            "fallbacks": sum(r["fallback"] for r in events),
            "prediction_receipts": content_hash(records),
            "scientific_conclusion": item["scientific_conclusion"],
            "paths": item["paths"],
        }
    )


def aggregate(reports: dict) -> dict:
    """A failed event never silently disappears from a headline average."""
    groups = defaultdict(list)
    metrics, values, features = [], [], []
    for name in sorted(reports):
        result = reports[name]
        scores = result["summary"]
        metrics.extend(result["events"])
        values.append(scores)
        groups[result["panel"]].append(scores["mean"])
        if result["diagnostics"] is not None:
            features.append(result["diagnostics"])
    if not values:
        raise ValueError("Empty evaluation")
    means = {k: _complete(v) for k, v in groups.items()}
    primary = _complete([s["mean"] for s in values])
    extra = observed.joint_counts(features) if len(features) == len(values) else None
    if extra is not None and extra["mean"] != primary:
        raise ValueError("Inconsistent aggregation")
    return locks.plain(
        {
            "variants": len(values),
            "panels": len(groups),
            "panel_means": means,
            "panel_mean": _complete(list(means.values())),
            "mean": primary,
            "event_summary": summarize(metrics),
            "sources": dict(Counter(v.get("source", "failed") for v in metrics)),
            "issued_paths": dict(Counter(v.get("paths", "failed") for v in metrics)),
            "fallbacks": sum(v["fallback"] for v in metrics),
            "paths": dict(Counter(v["paths"] for v in reports.values())),
            "specifications": dict(
                Counter(v["scientific_conclusion"] for v in reports.values())
            ),
            "diagnostics_available": len(features),
            "diagnostics": extra,
        }
    )


def evaluate(
    directory: Path,
    expected: str,
    schedules: Path,
    batch_id: str,
    predictions: Path,
    issued_id: str,
    outcomes: Path,
    key_id: str,
    out: Path,
) -> dict:
    """Open the key only after checking every sealed forecast against its input."""
    cold.separate(out, [directory, schedules, predictions, outcomes])
    method = freeze.load(directory, expected)
    public = ids.read(schedules, batch_id)
    committed = ids.read(predictions, issued_id)
    issue.validate(method, public, committed)
    with _lock(out):
        pin = ids.write(
            out / "plan.json",
            {
                "method": expected,
                "request": batch_id,
                "outcomes": key_id,
                "predictions": issued_id,
                "split": public["split"],
            },
        )
        panels = _restore(method, public, ids.read(outcomes, key_id))
        reports, receipts = {}, {}
        for name, item in method["tasks"].items():
            tag = item["binding"]["public"]
            data = task(item, panels[name], committed["predictions"][tag])
            reports[name] = data
            check = ids.write(
                out / tag / "scores.json", {"plan": pin[ids.DIGEST], "value": data}
            )
            receipts[name] = check[ids.DIGEST]
        return ids.write(
            out / "summary.json",
            {
                "plan": pin[ids.DIGEST],
                "split": public["split"],
                "scores": receipts,
                **aggregate(reports),
            },
        )
