"""Compare two sealed choices per training complement, without fitting or fallback."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import integrated_forecast
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import forecast_decision, joint_forecast_score, matched_locks
from scripts import score_matched_revisions as replay
from scripts.run_public_cstr_discovery import checkpoint

ARMS = ("baseline", "recovery")


def _export(choice: dict, omitted: list) -> None:
    """Check the selected vector and forecast route before reading outcomes."""
    model = choice["model"]
    if (
        choice["omitted"] != omitted
        or choice["route"] not in ("original", "warning", "abstain")
        or (choice["route"] == "abstain") != (model is None)
    ):
        raise ValueError("Mismatched omission or route")
    if model is None:
        return
    if (
        model.get("guarded") is not True
        or model.get("status") != "selected"
        or model.get("artifact_sha256")
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Unsealed or unguarded export")
    integrated_forecast._verify(model["contract"], model["spec"], model["fit"])


def _verify(root: Path, source: Path) -> tuple:
    """Require both complete choice inventories before opening any trajectory."""
    original, prior = matched_locks.receipts._index(source)
    cases = original["construction"]["cases"]
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "locked.json")
    if (
        cases.keys() != set(replay.study.TASKS)
        or plan["protocol"] != "recovery-panel-1"
        or plan.get("training_only", True) is not True
        or plan["source"] != prior["artifact_sha256"]
        or plan["labels"] != prior["choices"]
        or lock["plan"] != plan["artifact_sha256"]
        or lock["choices"].keys() != prior["choices"].keys()
    ):
        raise ValueError("Incomplete or mismatched training locks")
    records = {}
    for label, digest in sorted(lock["choices"].items()):
        task, fold = label.split("/")
        case = cases[task]
        omitted = case["splits"][fold]
        a = sealed_read(source / label / "choice.json")
        cov = sealed_read(source / label / "coverage.json")
        b = sealed_read(root / label / "choice.json")
        if (
            a["artifact_sha256"] != prior["choices"][label]
            or a["plan"] != prior["plan"]
            or cov["plan"] != prior["plan"]
            or a["coverage"] != cov["artifact_sha256"]
            or cov["input"]["omitted"] != omitted
            or b["artifact_sha256"] != digest
            or b["plan"] != lock["plan"]
            or b.get("label", label) != label
            or b["source"] != a["artifact_sha256"]
            or (a["joint"] is None and b["model"] is not None)
        ):
            raise ValueError(f"Unbound recovery choice for {label}")
        for choice in (a, b):
            _export(choice, omitted)
        records[label] = (cov["input"], dict(zip(ARMS, (a, b), strict=True)))
    return original, lock, records


def _panels(original: dict, records: dict) -> dict:
    """Bind all rows and verify normalization even for newly recovered decisions."""
    panels = {}
    for task, case in original["construction"]["cases"].items():
        text, rows, data = replay.study.engine._input(task, [])
        if data != case["data"]:
            raise ValueError("Training release changed")
        public = replay.study.engine.intake.public.PUBLIC / data["release"]
        panel = {}
        for fold, omit in case["splits"].items():
            expected, choices = records[f"{task}/{fold}"]
            train = [r for r in rows if r["trajectory_id"] not in omit]
            hold = [r for r in rows if r["trajectory_id"] in omit]
            if expected != data | {
                "events": [r["trajectory_id"] for r in train],
                "fold_sha256": content_hash(train),
                "omitted": omit,
            }:
                raise ValueError("Different training complement")
            contract = replay.study.engine.prose_reader.incumbent(text, train)[1]
            signals = integrated_forecast.inputs(train[0])
            layout = {k: sorted(v) for k, v in signals.items() if k != "time"}
            # Reproduce staged_fit_search.Search's overflow-safe training scales.
            keys = sorted(contract["targets"])
            obs = solver._targets(solver._rows(train, "train"), keys)
            mag = np.maximum(np.max(abs(obs), axis=1), 1e-8)
            scales = np.maximum((obs / mag[:, None]).std(axis=1) * mag, 1e-8)
            for choice in choices.values():
                m = choice["model"]
                if m and (
                    m["contract"] != contract
                    or m["layout"] != layout
                    or m["fit"]["scales"]
                    != dict(zip(keys, scales.tolist(), strict=True))
                ):
                    raise ValueError("Changed contract, layout or scales")
            panel[fold] = (public, train, hold, choices)
        panels[task] = panel
    return panels


def _issues(arms: dict, pair: dict) -> list[str]:
    """Compare common events so coverage gains cannot mask regressions."""
    old, new = (arms[arm] for arm in ARMS)
    flags = []
    if old["decision"]["full"] and not new["decision"]["full"]:
        flags.append("lost_full_fit")
    if old["passed_with_review"] and not new["passed_with_review"]:
        flags.append("lost_pass")
    if pair["lost"]:
        flags.append("lost_forecast")
    if new["failed"]:
        flags.append("rollout_failure")
    if any(
        f["review"] != "verified"
        for f in new["folds"].values()
        if f["route"] != "abstain"
    ):
        flags.append("unverified_mechanism")
    if (pair["mean_delta_nmse"] or 0) > 0:
        flags.append("mean")
    if (pair["worst_after"] or 0) > (pair["worst_before"] or 0):
        flags.append("worst")
    if pair["missed_delta"] > 0:
        flags.append("more_events_with_missed_extrema")
    flags.extend(
        "target/" + k for k, v in pair["per_target_delta_nmse"].items() if v > 0
    )
    return flags


def _case(out: Path, pin: str, panel: dict, limit: float) -> dict:
    folds = {k: {} for k in ARMS}
    events = {k: {} for k in ARMS}
    for fold, (public, train, hold, choices) in panel.items():
        for arm, choice in choices.items():
            d = {**choice, "arms": {arm: {"model": choice["model"]}}}
            key = content_hash([pin, choice["artifact_sha256"], arm, fold])
            rec = checkpoint(
                out / fold,
                arm,
                key,
                partial(replay._evaluate, public, train, hold, d, arm),
            )
            if sorted(r["event"] for r in rec["rows"]) != choice["omitted"]:
                raise ValueError("Missing or duplicate omitted forecasts")
            events[arm].update({r["event"]: r for r in rec["rows"]})
            folds[arm][fold] = {
                "route": choice["route"],
                "reason": choice.get("reason"),
                "review": (rec["review"] or {}).get("status"),
                "evaluation": content_hash(rec),
                "omitted": choice["omitted"],
            }
    arms = {}
    for arm, ledger in events.items():
        rows = list(ledger.values())
        decision = forecast_decision.summarize(
            rows, folds[arm]["full"]["route"] != "abstain", limit=limit
        )
        arms[arm] = {
            "folds": folds[arm],
            "decision": decision,
            "passed_with_review": decision["passed"]
            and all(f["review"] == "verified" for f in folds[arm].values()),
            "failed": sum(r["status"] == "failed" for r in rows),
            "abstained": sum(r["status"] == "abstained" for r in rows),
            "excursion_misses": sum(bool(r.get("misses")) for r in rows),
            "issued_landmarks": replay._landmarks(rows),
        }
    a, b = (events[arm] for arm in ARMS)
    pair = replay._paired(a, b)
    ids = list(pair["by_event"])
    pair["per_target_delta_nmse"] = {
        k: fmean(b[i]["per_target"][k] - a[i]["per_target"][k] for i in ids)
        for k in (a[ids[0]]["per_target"] if ids else ())
    }
    pair["worst_before"] = max((a[i]["nmse"] for i in ids), default=None)
    pair["worst_after"] = max((b[i]["nmse"] for i in ids), default=None)
    pair["missed_delta"] = sum(bool(b[i]["misses"]) - bool(a[i]["misses"]) for i in ids)
    compact = {
        arm: {
            k: {
                f: v
                for f, v in r.items()
                if f not in ("observed", "predicted", "time", "landmarks")
            }
            for k, r in ledger.items()
        }
        for arm, ledger in events.items()
    }
    return {
        "arms": arms,
        "paired": pair,
        "issues": _issues(arms, pair),
        "events": compact,
    }


def _aggregate(cases: dict) -> dict:
    totals, all_events = {}, {}
    for arm in ARMS:
        panels = [case["arms"][arm] for case in cases.values()]
        folds = [f for p in panels for f in p["folds"].values()]
        events = {
            f"{k}/{e}": r for k, c in cases.items() for e, r in c["events"][arm].items()
        }
        all_events[arm] = events
        issued = {e: r["nmse"] for e, r in events.items() if r["status"] == "forecast"}
        totals[arm] = {
            "routes": dict(Counter(f["route"] for f in folds)),
            "reviews": dict(Counter(f["review"] for f in folds if f["review"])),
            "expected": len(events),
            "forecasted": len(issued),
            "issued_nmse": fmean(issued.values()) if issued else None,
            "worst_issued": max(issued.values(), default=None),
            "worst_event": max(issued, key=issued.get, default=None),
            **{
                k: sum(p[k] for p in panels)
                for k in (
                    "passed_with_review",
                    "failed",
                    "abstained",
                    "excursion_misses",
                )
            },
        }
    return {
        "arms": totals,
        "paired": replay._paired(*(all_events[arm] for arm in ARMS)),
        "issues": {k: c["issues"] for k, c in cases.items() if c["issues"]},
    }


def score(root: Path, source: Path, out: Path) -> dict:
    """Verify both archives, then independently replay without changing choices."""
    for parent in (root.resolve(), source.resolve()):
        if out.resolve().is_relative_to(parent) or parent.is_relative_to(out.resolve()):
            raise ValueError("Use a separate score directory")
    original, lock, records = _verify(root, source)
    panels = _panels(original, records)
    files = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                replay,
                replay.review,
                replay.review.prior,
                replay.study,
                matched_locks.receipts,
                forecast_decision,
                joint_forecast_score,
            )
        ),
    ]
    with _lock(out):
        plan = sealed_write(
            out / "plan.json",
            {
                "protocol": "score-recovery-panel-1",
                "training_only": True,
                "lock": lock["artifact_sha256"],
                "implementation": _source_identity(),
                "runtime": _runtime(),
                "scripts": {p.name: content_hash(p.read_text()) for p in files},
            },
        )
        pin = plan["artifact_sha256"]
        cases = {
            name: _case(out / name, pin, panel, original["policy"]["limit"])
            for name, panel in panels.items()
        }
        return sealed_write(
            out / "summary.json",
            {
                "training_only": True,
                "evaluation": pin,
                "cases": cases,
                "aggregate": _aggregate(cases),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    print(score(**vars(cli.parse_args()))["aggregate"]["arms"])
