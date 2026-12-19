"""Probe issued forecasts when a previously constant external input changes.

The comparison changes one input, never the fitted equation or the chosen
method. It uses no post-initial target values. An altered input is a model
probe and need not represent a physically available intervention.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import batch, issue


def altered(coverage: dict, e: dict) -> dict:
    """Form controls for varying inputs that had exactly zero fitting range."""
    design = {}
    if set(e) != {"time", "initial", "inputs", "auxiliaries", "covariates"}:
        raise ValueError("Only prediction inputs allowed")
    for k, series in sorted(e["inputs"].items()):
        summary = coverage["signals"][k]
        if summary["role"] != "inputs":
            raise ValueError("Different channel role")
        low, high = summary["range"]
        if low == high and any(val != low for val in series):
            design[k] = e | {"inputs": e["inputs"] | {k: [low] * len(series)}}
    return design


def difference(t: list[float], a: dict, b: dict) -> dict:
    """Return the signed largest sample, time and RMS without a noise assumption."""
    if a.keys() != b.keys() or not a:
        raise ValueError("Expected matching forecast targets")
    results = {}
    for y in sorted(a):
        if len(a[y]) != len(t) or len(b[y]) != len(t):
            raise ValueError("Time grid mismatch")
        delta = np.asarray(a[y], dtype=np.float64) - np.asarray(b[y], dtype=np.float64)
        k = int(np.argmax(abs(delta)))
        size = float(abs(delta[k]))
        results[y] = {
            "same_samples": size == 0,
            "signed_change": float(delta[k]),
            "time": t[k] if size else None,
            "rms": size * float(np.sqrt(np.mean((delta / size) ** 2))) if size else 0.0,
        }
    return results


def probe(context: dict, events: dict, records: list[dict]) -> list[dict]:
    """Compare to a control simulated by the original method, even on failure."""
    reported = dict(zip(sorted(events), records, strict=True))
    checks = []
    for eid, e in sorted(events.items()):
        old = reported[eid]
        if old["design"] != content_hash(e):
            raise ValueError("Wrong request")
        variations = altered(context["fit"]["coverage"], e)
        if (
            set(variations)
            != set(old["support"]["unvaried_in_training"]) & e["inputs"].keys()
        ):
            raise ValueError("Changed support disclosure")
        for driver, control in variations.items():
            method = old["method"]
            ref = issue.forecast(context, control)["attempts"][method]
            other = [
                j
                for j, x in sorted(events.items())
                if x == control and reported[j]["method"] == method
            ]
            if any(reported[j]["attempts"][method] != ref for j in other):
                raise ValueError("Counterpart did not reproduce")
            item = {
                "event": eid,
                "input": driver,
                "constant": control["inputs"][driver][0],
                "method": method,
                "matched_omissions": other,
                "status": ref["status"],
            }
            if ref["status"] == "forecast":
                actual = old["attempts"][method]
                item.update(
                    changes=difference(
                        e["time"], actual["predicted"], ref["predicted"]
                    ),
                    control_warnings=ref.get("warnings", []),
                    simulation_steps=[actual.get("steps"), ref.get("steps")],
                )
            else:
                item["reason"] = ref["reason"]
            checks.append(item)
    return checks


def run(
    out: Path, forecasts: Path, base: Path, numerical: Path, paths: list[Path]
) -> dict:
    """Recycle only sealed observations of supplied inputs, starts and predictions."""
    with _lock(out):
        panel = batch.verify(forecasts, base, numerical, paths)
        plan = locks.pin(
            out,
            {"forecasts": panel["artifact_sha256"]},
            {
                "analysis": content_hash(Path(__file__).read_text()),
                "method": issue.identity(),
            },
        )
        all_records = []
        requested = 0
        for p in sorted(paths):
            _, rows = release.packet(p)
            for key in sorted(k for k in panel["records"] if k.split("/")[0] == p.name):
                receipt = sealed_read(forecasts / key / "receipt.json")
                if not receipt["events"]:
                    continue
                events = batch.requests(rows, receipt["events"])
                requested += len(events)
                predictions = sealed_read(forecasts / key / "predictions.json")[
                    "value"
                ]["forecasts"]
                if not any(
                    set(d["support"]["unvaried_in_training"]) & e["inputs"].keys()
                    for d, e in zip(
                        predictions, [events[j] for j in sorted(events)], strict=True
                    )
                ):
                    continue

                def compute(
                    k=key,
                    requests=events,
                    original=predictions,
                    pin=receipt["decision"],
                ):
                    ctx = issue.context(numerical / k, base / k, pin)
                    return {"probes": probe(ctx, requests, original)}

                subset = locks.stage(out / key, "sensitivity", plan, compute)
                all_records.extend({"key": key, **r} for r in subset["probes"])
        if requested != panel["requested"]:
            raise ValueError("Different requested event count")
        return sealed_write(
            out / "summary.json",
            {
                "plan": plan,
                "requests": requested,
                "comparisons": all_records,
                "scope": "Same equation with one external input at its "
                "constant fitting value. Conditional sensitivity only. "
                "No target comparison, scientific decision or model change.",
            },
        )


if __name__ == "__main__":
    cli = batch.arguments()
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    result = run(args.out, args.root, args.base, args.numerical, args.public)
    print(result["artifact_sha256"], len(result["comparisons"]))
