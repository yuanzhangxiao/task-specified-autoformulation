"""Read the three registered batches for post-scoring review. No fitting or ranking."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from scripts.coupled_revision.audit import panel_id
from scripts.formal_evaluation import freeze, score
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks.observed import joint_counts
from scripts.validation_review import study as common

from . import responses
from .design import design, neutral
from .equations import FORECAST, registered

RESULTS = ids.PROJECT / "configs/phase_c_heldout_results_v1.json"
ID = "aeb4f4e28d6a1e99dbbc4aaffeea7d68d6566d8ad108ee8ad02d09eb954ace02"


def results() -> dict:
    """Bind the score, independent reconstruction and numerical replay together."""
    if ids.sha(RESULTS) != ID:
        raise ValueError("Changed result commitments")
    pins = json.loads(RESULTS.read_bytes())
    if (
        pins["forecast_registration"] != FORECAST
        or pins["split"] != "test"
        or pins["method"] != registered()["method"]
    ):
        raise ValueError("Different forecast commitments")
    return pins


def _view(name: str, checks: dict) -> dict:
    """Human labels only. The scorer never reads these descriptions."""
    parts = name.removeprefix("phase_c_").split("_")
    if parts[0] == "detention":
        return {
            "family": "Basin",
            "label": parts[1].capitalize()
            + " basin · "
            + parts[2].replace("noise", "noise "),
            "presentation": "single",
            "source": "new storms",
            "protocols": [
                "low_upstream",
                "low_local",
                "low_both",
                "wet_neither",
                "wet_local",
                "wet_both",
            ],
        }
    parts = set(parts)
    (tier,) = parts & {"easy", "hard"}
    (condition,) = parts & {"canonical", "perturbed"}
    (lang,) = parts & {"functional", "opaque", "named", "obfuscated"}
    if parts & {"t1", "t2"}:
        (task,) = parts & {"t1", "t2"}
        family = task.upper()
        label = family + " " + condition
    elif lang in {"functional", "opaque"}:
        family, label = "alien_device", "Alien device"
    else:
        family, label = "cstr", "CSTR"
    protocols = [x["id"] for x in checks["references"][f"{family}/{condition}"]]
    return {
        "family": label.split(" ")[0],
        "label": label + " " + tier,
        "presentation": lang,
        "source": "reserved",
        "protocols": protocols,
    }


def _case(
    item: dict,
    view: dict,
    rows: list,
    test: dict,
    train: dict,
    val: dict,
    requests: dict[str, list],
) -> dict:
    diag = test["diagnostics"]
    groups = common._groups(diag)
    events = []
    for i, (row, e, slot, protocol) in enumerate(
        zip(rows, test["events"], requests["test"], view["protocols"], strict=True)
    ):
        if row["trajectory_id"] != e["event"] or e["event"] != neutral(i):
            raise ValueError("Event IDs or order differ")
        events.append(
            {
                **e,
                "protocol": protocol,
                "schedule": slot["schedule"],
                "observed": row["targets"],
                "overlap": {
                    k: common._comparison(slot, requests[k]) for k in ("train", "val")
                },
                "criteria": {y: groups[i, y] for y in diag["targets"]},
            }
        )
    return {
        **view,
        "interface": item["interface"],
        "panel": item["panel"],
        "test_panel": panel_id(rows),
        "formal": item["binding"]["formal"],
        "assumptions": item["assumptions"],
        "targets": diag["targets"],
        "events": events,
        "counts": joint_counts([diag]),
        "contrasts": diag["contrasts"],
        "landmarks": diag["landmarks"],
        "train": train["summary"]["mean"],
        "validation": val["summary"]["mean"],
        "test": test["summary"]["mean"],
        "per_target": test["per_target"],
        "scales": test["scales"],
        "paths": test["paths"],
        "conclusion": test["scientific_conclusion"],
    }


def _group(views: list[dict]) -> dict:
    fields = ("train", "validation", "test")
    by_panel = defaultdict(list)
    for c in views:
        by_panel[c["panel"]].append(c["test"])
    event_values = [e["nmse"] for c in views for e in c["events"]]
    return {
        "variants": len(views),
        "panels": len(by_panel),
        "events": len(event_values),
        **{k: fmean(c[k] for c in views) for k in fields},
        "panel_mean": fmean(fmean(v) for v in by_panel.values()),
        "median_event": median(event_values),
        "worst_event": max(event_values),
        "feature": [sum(c["counts"]["complete"][i] for c in views) for i in (0, 1)],
        "response": [sum(c["counts"]["contrasts"][i] for c in views) for i in (0, 1)],
    }


def describe(cases: dict) -> dict:
    """Keep presentation, unique numerical panel and event denominators separate."""
    panels = defaultdict(set)
    sizes = {}
    for c in cases.values():
        panels[c["panel"]].add(c["test_panel"])
        sizes[c["test_panel"]] = len(c["events"])
    if len(panels) != len(sizes) or any(len(v) != 1 for v in panels.values()):
        raise ValueError("Panel membership changed")
    events = [e for c in cases.values() for e in c["events"]]
    errors = [e["nmse"] for e in events]
    pairs = [p for c in cases.values() for p in c["contrasts"]["pairs"]]
    peaks = [p for c in cases.values() for p in c["landmarks"]]
    return {
        "panels": len(panels),
        "one_view_events": sum(sizes.values()),
        "histories": sum(len(e["observed"]) for e in events),
        "scored_samples": sum(
            len(y) - 1 for e in events for y in e["observed"].values()
        ),
        "overlap": {
            s: {
                k: sum(e["overlap"][s][k] for e in events)
                for k in ("seen_schedule", "seen_inputs")
            }
            for s in ("train", "val")
        },
        "groups": {
            dim: {
                g: _group([c for c in cases.values() if c[dim] == g])
                for g in sorted({c[dim] for c in cases.values()})
            }
            for dim in ("source", "family", "label")
        },
        "largest_four_share": (
            sum(sorted(errors, reverse=True)[:4]) / sum(errors) if sum(errors) else None
        ),
        "contrasts": {
            k: [
                sum(
                    p["adequate"]
                    for p in pairs
                    if bool(p["changed_auxiliaries"]) == flag
                ),
                sum(bool(p["changed_auxiliaries"]) == flag for p in pairs),
            ]
            for k, flag in (("same_auxiliaries", False), ("changed_auxiliaries", True))
        },
        "peak_pair": [
            sum(bool(p["predicted_pair"]) for p in peaks if p["observed_pair"]),
            sum(bool(p["observed_pair"]) for p in peaks),
        ],
        "extra_pair": [
            sum(bool(p["predicted_pair"]) for p in peaks if not p["observed_pair"]),
            sum(not p["observed_pair"] for p in peaks),
        ],
    }


def _batch(root: Path, method: dict, expected: str, request: str, split: str) -> tuple:
    plan, summary, scores = common._scores(root, method, expected, split)
    if plan["request"] != request:
        raise ValueError("Wrong request")
    req = ids.read(root / "intake/public/requests.json", request)
    if req["split"] != split or req["method"] != method[ids.DIGEST]:
        raise ValueError("Wrong split or method")
    # Only training and test labels are needed for the registered contrast.
    rows = (
        {}
        if split == "val"
        else score._restore(
            method,
            req,
            ids.read(root / "intake/private/outcomes.json", plan["outcomes"]),
        )
    )
    return plan, summary, scores, req["batch"], rows


def read(root: Path, training: Path, validation: Path) -> dict:
    """Refuse changed identities, mismatched models or missing scores."""
    p, pins, spec = results(), registered(), design()
    method = freeze.load(root / "method", p["method"])
    independent = ids.read(root / "audit/summary.json", p["audit"])
    equations = ids.read(root / "equations/equations.json", p["equations"])["records"]
    checks = ids.read(root / "intake/private/checks.json", pins["checks"])
    delivery = ids.read(root / "delivery/receipt.json", pins["deployment"])
    plan, summary, test, req, rows = _batch(
        root, method, p["summary"], pins["request"], "test"
    )
    _, fit, train, tr, fitted = _batch(
        training, method, spec["training_score"], spec["training_request"], "train"
    )
    _, dev, val, va, _ = _batch(
        validation, method, spec["validation_score"], spec["validation_request"], "val"
    )
    if (
        summary["plan"] != p["plan"]
        or any(plan[k] != pins[k] for k in plan.keys() & pins.keys())
        or any(delivery[k] != pins[k] for k in ("method", "request"))
        or independent["verified_scores"] != summary["scores"]
        or any(summary[k] != v for k, v in independent["summary"].items())
        or equations.keys() != test.keys()
        or checks["plan"] != pins["plan"]
    ):
        raise ValueError("Review does not match the audited run")
    cases, pulses = {}, {}
    for n, item in method["tasks"].items():
        tag = item["binding"]["public"]
        if any(
            e["model"] != equations[n]["model"] or e["fallback"]
            for run in (train, val, test)
            for e in run[n]["events"]
        ):
            raise ValueError("This report requires the same model throughout")
        case = _case(
            item,
            _view(n, checks),
            rows[n],
            test[n],
            train[n],
            val[n],
            {"train": tr[tag], "val": va[tag], "test": req[tag]},
        )
        if case["family"] == "T2":
            pulses[n] = responses.pulse(
                case["formal"], fitted[n], rows[n], train[n], test[n]
            )
        cases[n] = case
    counts = describe(cases)
    if (
        any(counts[k] != pins[k] for k in ("panels", "histories", "scored_samples"))
        or len(pulses) != 8
    ):
        raise ValueError("Unregistered denominators")
    return {
        "receipts": {"forecast": pins, "results": p},
        "cases": cases,
        "pulses": pulses,
        "models": equations,
        "test": summary,
        "training": fit,
        "validation": dev,
        "counts": counts,
        "audit": independent["qualifications"],
        "reference_checks": checks,
    }
