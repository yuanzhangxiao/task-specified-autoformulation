"""Lock three arms of the warning-triggered comparison before forecast scoring."""

from __future__ import annotations

import argparse
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import fit_information, integrated_forecast
from autoformalism.staged_topology import content_hash
from scripts import (
    matched_budget,
    matched_level_refit,
    matched_locks,
    matched_paired_refit,
    refit_feedback,
    run_joint_rehearsal,
    score_matched_revisions,
)

POLICY = {
    "trigger": "warning only, inherit all routes and abstentions",
    "budget": {"batches": 1024, "seconds": 300},
    "budget_scope": (
        "shared per-arm limit for all refitting, screening, "
        "checking and retries on this label"
    ),
    "starts": 2,
    "max_calls_per_start": 220,
    "additional_retries": 0,
    "intervention": "largest unexposed output NMSE with inherited response protections",
    "ordinary": "largest output NMSE or worst event for a scalar",
    "menu": "one curvature, product or memory by conditional gain",
    "retention": "keep verified control on uncertainty, else original",
    "primary": (
        "compare revision with control and baseline "
        "on jointly issued training-fold forecasts"
    ),
    "freeze": (
        "require unchanged coverage and mechanism pass, "
        "no higher task mean, worst event or per-target mean, "
        "and no additional missed extrema"
    ),
}


def implementation() -> str:
    """Bind the research code, wrappers and assessment to this plan."""
    paths = sorted(Path(__file__).parent.glob("*.py"))
    return content_hash(
        [
            _runtime(),
            _source_identity(),
            {
                p.name: content_hash(p.read_text())
                for p in paths
                if p.name.startswith(
                    (
                        "matched_",
                        "score_matched_",
                        "run_matched_",
                        "screen_",
                        "align_",
                        "refit_",
                        "load_",
                        "coupled_",
                        "check_coupled_",
                        "confirm_selective",
                        "audit_selective",
                        "sensitivity_",
                        "run_joint_",
                        "run_response_",
                        "review_interpreted",
                        "joint_forecast",
                        "forecast_decision",
                        "protected_response",
                        "continue_guarded_",
                    )
                )
            },
        ]
    )


def register(root: Path, out: Path) -> dict:
    """Bind all choices before running the first worker. No event scores here."""
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Do not write into historical inputs")
    prior = matched_locks.index(root)
    if {label.split("/")[0] for label in prior["labels"]} != set(
        run_joint_rehearsal.TASKS
    ):
        raise ValueError("Expected five complete task panels")
    return sealed_write(
        out / "plan.json",
        {
            "protocol": "matched-revision-1",
            "source": prior["artifact_sha256"],
            "labels": prior["choices"],
            "policy": POLICY,
            "implementation": implementation(),
        },
    )


def _admit(packet: dict, candidate: dict | None, tag: str) -> tuple[dict, dict]:
    """Replay only the fitting subset. Preserve each public forecast boundary."""
    model = packet["model"]
    if candidate is None:
        return model, {}
    spec, fit = candidate["spec"], candidate["fit"]
    if (
        fit["scales"] != model["fit"]["scales"]
        or candidate["seed"] != packet["seed"]
        or (spec == model["spec"]) != (tag == "control")
    ):
        raise ValueError("Incompatible terminal")
    integrated_forecast._verify(packet["contract"], spec, fit)
    engine = refit_feedback.engine_for(packet | {"spec": spec, "fit": fit})
    info = fit_information.assess(engine, fit["parameters"])
    checks = {
        "sensitivity": info["status"],
        "calls": info["calls"],
        "reasons": info["reasons"],
    }
    if info["status"] not in {"locally_constrained", "weak", "fixed"}:
        return model, checks | {"withheld": "sensitivity"}
    new = {k: v for k, v in model.items() if k != "artifact_sha256"}
    new.update(
        spec=spec,
        fit=fit,
        id=model["id"] + "-" + tag,
        pin=content_hash([model["artifact_sha256"], tag, spec, fit]),
    )
    new["artifact_sha256"] = content_hash(new)
    predictions = integrated_forecast.predict(
        new, [integrated_forecast.inputs(r) for r in packet["train"]]
    )
    replay = engine.replay({"parameters": fit["parameters"]})
    if (
        not replay
        or replay[0] != fit
        or predictions != [r["predicted"] for r in replay[1]["curves"]]
    ):
        raise ValueError("Export differs from accepted training replay")
    return new, checks | {
        "nmse": replay[1]["nmse"],
        "per_target": replay[1]["per_target"],
    }


def compare(packet: dict, folder: Path) -> tuple[dict, dict]:
    """A complete label is the resumable unit. Keep timings outside choice hashes."""
    old = packet.get("model")
    arms = {k: {"model": old, "changed": False} for k in score_matched_revisions.ARMS}
    timing = {}
    result = {
        "arms": arms,
        "status": "unchanged_" + packet["route"],
        "work": packet["work"],
        "gate": {},
        "control_calls": 0,
        "revision_calls": 0,
        "screen_calls": 0,
    }
    if packet["route"] != "warning":
        return result, timing
    if packet["status"] != "ready" or not packet["numerical_agreement"]:
        raise ValueError("Unconfirmed warning")
    meter = matched_budget.Budget(**POLICY["budget"])

    def control(candidate, calls):
        if "control" in result["gate"]:
            raise ValueError("Control already fixed")
        model, checks = _admit(packet, candidate, "control")
        timing["control_cpu"] = meter.elapsed()
        if timing["control_cpu"] > meter.seconds:
            raise matched_budget.Exhausted("process_cpu_limit")
        result.update(control_calls=calls, control_work=meter.snapshot())
        result["gate"]["control"] = checks
        arms["control"] = {"model": model, "changed": model != old}
        arms["revision"] = {"model": model, "changed": False}

    try:
        with tempfile.TemporaryDirectory(dir=folder) as tmp, meter.measure():
            budget = POLICY["max_calls_per_start"]
            if "restricted" in packet:
                report = matched_paired_refit.run(packet, budget, Path(tmp), control)
            else:
                report = matched_level_refit.run(packet, budget, control)
            if (
                "control" not in result["gate"]
                or report["control_calls"] != result["control_calls"]
            ):
                raise ValueError("Control was not settled before editing")
            result.update(
                {k: v for k, v in report.items() if k not in ("control", "revision")}
            )
            if report["revision"] is not None:
                if report["status"] != "challenger_supported":
                    raise ValueError("Unconfirmed challenger")
                model, checks = _admit(packet, report["revision"], "revision")
                result["gate"]["revision"] = checks
                if model != old:
                    arms["revision"] = {"model": model, "changed": True}
                else:
                    result["status"] = "unresolved_export"
    except matched_budget.Exhausted as exc:
        result["status"] = str(exc)
        arms["revision"] = {"model": arms["control"]["model"], "changed": False}
    timing["total_cpu"] = meter.elapsed()
    result["total_work"] = meter.snapshot()
    result.setdefault("control_work", meter.snapshot())
    return result, timing


def _job(source: Path, out: Path, label: str, pin: str, expected: str) -> dict:
    """Verify the common checkpoint, then compute one isolated training decision."""
    folder = out / label
    with _lock(folder):
        path = folder / "decision.json"
        if path.exists():
            d = sealed_read(path)
            if d["plan"] != pin or d["source"] != expected or d["label"] != label:
                raise ValueError("Stale choice")
            return d
        start = time.monotonic()
        packet = matched_locks.load(source, label)
        if packet["choice_sha256"] != expected:
            raise ValueError("Changed training lock")
        result, timing = compare(packet, folder)
        d = result | {
            "plan": pin,
            "source": expected,
            "label": label,
            "omitted": packet["omitted"],
            "route": packet["route"],
            "packet_sha256": packet["packet_sha256"],
        }
        times = folder / "times.json"
        if not times.exists():
            sealed_write(
                times,
                timing | {"choice": content_hash(d), "wall": time.monotonic() - start},
            )
        if sealed_read(times)["choice"] != content_hash(d):
            raise ValueError("New run differs from interrupted timing receipt")
        return sealed_write(path, d)


def run(source: Path, out: Path, workers: int) -> dict:
    """No scoring is possible until the complete 25-way lock is committed."""
    with _lock(out):
        plan = register(source, out)
        pin = plan["artifact_sha256"]
        print("Registered", pin, flush=True)
        decisions = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [
                pool.submit(_job, source, out, label, pin, expected)
                for label, expected in plan["labels"].items()
            ]
            for future in as_completed(jobs):
                d = future.result()
                decisions[d["label"]] = d["artifact_sha256"]
                print(
                    d["label"],
                    d["status"],
                    d.get("total_work", {}).get("batches", 0),
                    flush=True,
                )
        if (
            decisions.keys() != plan["labels"].keys()
            or plan["implementation"] != implementation()
        ):
            raise ValueError("Incomplete or changed comparison")
        return sealed_write(out / "locked.json", {"plan": pin, "choices": decisions})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    print(run(a.source, a.out, a.workers)["artifact_sha256"])
