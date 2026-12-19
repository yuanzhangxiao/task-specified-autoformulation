"""Public training packet to an auditable scientific report and guarded forecasts.

The research interface composes the frozen estimator and disclosure procedure.
It does not change either. Predictions remain separate from training.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash

from . import disclosure, frozen, language, locks, precision, release, start_audit

PROTOCOL = "graph-research-3-report-2"


def identity() -> dict:
    return {
        "protocol": PROTOCOL,
        "implementation": locks.revision("research", "start_audit", "precision"),
        "disclosure": disclosure.implementation(),
    }


def _models(o: dict) -> list[dict]:
    if not o["payload"]:
        return []
    p = o["payload"] if o["engine"] == "bounded" else o["payload"]["choice"]
    results = []
    for i, m in enumerate([p["model"], *p.get("alternatives", [])]):
        if o["engine"] in ("signed", "protected"):
            detail = {
                "formula": m["spec"]["formula"],
                "parameters": m["fit"]["parameters"],
                "targets": m["contract"]["targets"],
                "graph": m["spec"]["graph"],
            }
        else:
            detail = {
                "equations": m["display"],
                "interpolation": m["rule"]
                if o["engine"] == "continuous"
                else "linear signals and linear transformed terms between substeps",
                "settings": m["settings"],
                "units": m.get(
                    "units",
                    "physical time and output units with displayed normalization",
                ),
                "targets": m["contract"]["targets"],
            }
        results.append({"index": i, **detail})
    return results


def _space(rows: list[dict]) -> dict:
    targets = sorted(rows[0]["targets"])
    starts = np.array([[1.0, *[r["targets"][k][0] for k in targets]] for r in rows])
    kernel = start_audit.training_kernel(starts)
    return {
        "targets": targets,
        "start_rank": starts.shape[1] - len(kernel),
        "kernel": [list(map(str, b)) for b in kernel],
        "signal_relations": disclosure.relations([inputs(r) for r in rows]),
    }


def _warn(space: dict, event: dict) -> dict:
    """Test equalities of the training design. This cannot change the forecast."""
    target = [1.0, *[event["initial"][k] for k in space["targets"]]]

    def dot(coeff, values):
        return sum(
            int(a) * Fraction(float(b)) for a, b in zip(coeff, values, strict=True)
        )

    unseen = any(dot(b, target) for b in space["kernel"])
    changed = []
    for name, w in space["signal_relations"].items():
        coeff = w["coefficients"]
        parts = [np.atleast_1d(event[w["role"]][k]) for k in coeff]
        if any(
            int(w["intercept"]) + dot(coeff.values(), x)
            for x in zip(*parts, strict=True)
        ):
            changed.append(name)
    return {
        "outside_measured_start_span": unseen,
        "broken_signal_relations": sorted(changed),
    }


def fit(root: Path, public: Path, rule: str = "gaussian") -> dict:
    """Only read public training data. A refusal is a first-class result."""
    with _lock(root):
        prompt, rows = release.packet(public)
        code = identity()
        digest = content_hash([prompt, rows])
        plan = locks.pin(root, {"public": digest, "rule": rule}, code)
        o = frozen.fit(root / "fit", prompt, rows, rule=rule)
        d = disclosure.run(root / "science", root / "fit", public)
        if (
            o["public"] != digest
            or d["export"] != o["artifact_sha256"]
            or code != identity()
        ):
            raise ValueError("Different science and forecast rosters")
        body = {k: o[k] for k in ("route", "engine", "action", "reason", "mode")}
        a = o["evidence"]
        science = {k: d[k] for k in ("assessment", "statements", "scope")}
        coverage = None
        if o["route"] != "abstain" or a["status"] == "assessed":
            coverage = precision.monitor([inputs(r) for r in rows])
        if a["status"] == "assessed":
            science["statements"] = precision.filter_report(
                language.interpret(prompt, rows), science["statements"], coverage, rule
            )
        if a.get("review"):
            science["review"] = a["review"]
        if a["status"] == "bounded":
            science["bounded_evidence"] = a["evidence"]
        if a.get("reason"):
            science["reason"] = a["reason"]
        if a.get("assumption"):
            science["assumption"] = a["assumption"]
            science["error_level"] = a["level"]
        if a["status"] == "assessed":
            science["simultaneous"] = {
                "rule": a["rule"],
                "evidence_events": a["cohort"],
                "unresolved_intersections": a["closure"]["unresolved"],
                "unverified_partitions": a["local"]["unverified"],
                "certificate": "fit/export.json#evidence",
            }
        return sealed_write(
            root / "report.json",
            locks.plain(
                {
                    "protocol": PROTOCOL,
                    "plan": plan,
                    "public": digest,
                    "training_only": True,
                    "method": content_hash(code),
                    "export": o["artifact_sha256"],
                    "disclosure": d["artifact_sha256"],
                    **body,
                    "scientific_review": science,
                    "obstructions": o["unmet"],
                    "identical_drivers": o["aliases"],
                    "guard_reasons": o["review"].get("reasons", []),
                    "models": _models(o),
                    "design": _space(rows) if o["route"] != "abstain" else None,
                    "coverage": coverage,
                    "numerical_scope": o["review"].get("scope"),
                    "note": (
                        "Challenges condition on exact supplied signals and starts. "
                        "Review sketches are separate from deployed models. "
                        "Several mechanisms can share a predictive path. "
                        "Use the sealed export for replay."
                    ),
                }
            ),
        )


def predict(root: Path, events: list, *, alternative: int = 0) -> dict:
    """Verify all seals, issue one reviewed model and attach extrapolation flags."""
    item = sealed_read(root / "report.json")
    outer = sealed_read(root / "fit/export.json")
    d = sealed_read(root / "science/summary.json")
    plan = sealed_read(root / "plan.json")
    if (
        item["protocol"] != PROTOCOL
        or item["method"] != content_hash(identity())
        or item["plan"] != plan["artifact_sha256"]
        or plan["code"] != identity()
        or item["export"] != outer["artifact_sha256"]
        or d["export"] != item["export"]
        or item["disclosure"] != d["artifact_sha256"]
        or item["public"] != outer["public"]
        or item["route"] != outer["route"]
        or item["route"] == "abstain"
    ):
        raise ValueError("A bound research report and issued model are required")
    if (
        not isinstance(events, list)
        or not events
        or any(
            not isinstance(e, dict)
            or e.keys() != {"initial", "inputs", "time", "auxiliaries", "covariates"}
            for e in events
        )
    ):
        raise ValueError("Use input-only events with measured starts")
    predictions = frozen.predict(outer, events, alternative=alternative)
    return {
        "report": item["artifact_sha256"],
        "alternative": alternative,
        "route": item["route"],
        "events": content_hash(events),
        "predictions": predictions,
        "design_warnings": [
            _warn(item["design"], e) | precision.ranges(item["coverage"], e)
            for e in events
        ],
    }


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True, dest="command")
    commands.add_parser("identity")
    train = commands.add_parser("fit")
    train.add_argument("--public", type=Path, required=True)
    train.add_argument("--root", type=Path, required=True)
    train.add_argument("--rule", choices=("gaussian", "paired"), default="gaussian")
    replay = commands.add_parser("predict")
    replay.add_argument("--root", type=Path, required=True)
    replay.add_argument("--events", type=Path, required=True)
    replay.add_argument("--alternative", type=int, default=0)
    replay.add_argument("--out", type=Path)
    opt = cli.parse_args(args)
    if opt.command == "identity":
        answer = {
            "protocol": PROTOCOL,
            "method": content_hash(identity()),
            "estimator": content_hash(frozen.implementation()),
        }
    elif opt.command == "fit":
        answer = fit(opt.root, opt.public, opt.rule)
    else:
        answer = predict(
            opt.root, release.read_json(opt.events), alternative=opt.alternative
        )
        if opt.out:
            saved = sealed_write(opt.out, answer)
            answer = {
                k: saved[k] for k in ("artifact_sha256", "route", "design_warnings")
            }
    print(json.dumps(answer, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
