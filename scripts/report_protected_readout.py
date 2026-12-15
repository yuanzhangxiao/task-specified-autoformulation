"""Compare protected proposals on matched training events."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts import plot_protected_readout as chart
from scripts import run_protected_readout as run

f = run.f


def differences(reference: dict, replay: dict, guard: dict) -> dict:
    """Report time-local residuals, including those hidden by an active NMSE cap."""
    changes = {}
    for base, curve in zip(reference["curves"], replay["curves"], strict=True):
        name = curve["trajectory_id"]
        if not name.startswith("train_") or any(
            curve[k] != base[k] for k in ("trajectory_id", "observed", "time")
        ):
            raise ValueError("Mismatched training curve")
        if any(
            not np.allclose(
                curve["predicted"][k], base["predicted"][k], atol=1e-8, rtol=0
            )
            for k in ("I", "Gp")
        ):
            raise ValueError("Changed upstream prediction")
        old = reference["event_targets"][name]["U"]
        new = replay["event_targets"][name]["U"]
        y = np.asarray(curve["observed"]["U"])
        p = np.asarray(curve["predicted"]["U"])
        err = p - y
        if not np.isfinite(err).all() or not np.isfinite([old, new]).all():
            raise ValueError("Nonfinite readout")
        i = 1 + int(np.argmax(abs(err[1:])))
        t = np.asarray(curve["time"])
        changes[name] = {
            "nmse": new,
            "delta": new - old,
            "cap": guard["caps"][name],
            "active": abs(new - guard["caps"][name]) <= run.policy.TOLERANCE,
            "max_abs_error": float(abs(err[i])),
            "at_minute": float(t[i]),
            "signed_error": float(err[i]),
            "peak_time_error": float(t[np.argmax(p)] - t[np.argmax(y)]),
            "peak_height_error": float(p.max() - y.max()),
        }
    if changes.keys() != guard["caps"].keys():
        raise ValueError("Unmatched event budgets")
    return changes


def _review(root: Path, record: dict) -> dict:
    review = f.sealed_read(root / "reviews" / (record["path"] + ".json"))["result"]
    if f.content_hash(review) != record["review_hash"]:
        raise ValueError("Mismatched independent replay")
    return review


def _compare(root: Path, base: dict, result: dict, recipe: dict) -> tuple:
    primary = result["protected"]
    choices = {
        "Reference": ("reference", "reference"),
        "Old square": ("original", "square"),
    }
    for arm, label in (("deterministic", "Runtime"), ("gpt_oss", "GPT-OSS")):
        key = primary["arms"].get(arm, {}).get("best_new")
        if key and ("protected", key) not in choices.values():
            choices[label] = ("protected", key)
    choices["Refit square"] = ("protected", "square")
    curves, metrics = {}, {}
    for label, (mode, key) in choices.items():
        if key != "reference" and result[mode]["candidates"][key]["worst"] is None:
            continue
        metrics[label] = {"source": [mode, key], "starts": {}}
        for start in f.STARTS:
            reference = base["common"]["starts"][start]
            trial = (
                reference
                if key == "reference"
                else _review(root, result[mode]["candidates"][key]["starts"][start])
            )
            changes = differences(reference, trial, recipe["limits"][start])
            if mode == "protected" and any(
                c["nmse"] > c["cap"] + run.policy.TOLERANCE for c in changes.values()
            ):
                raise ValueError("Protected candidate violates an event cap")
            metrics[label]["starts"][start] = changes
            if start == f.STARTS[0]:
                curves[label] = trial["curves"]
    return curves, metrics


def report(root: Path, deterministic_only: bool = False) -> dict:
    """Rebind cached predictions, no refitting, selection or model calls."""
    name = "deterministic" if deterministic_only else "summary"
    summary = f.sealed_read(root / (name + ".json"))
    plan = f.sealed_read(root / "plan.json")
    policy = f.sealed_read(root / "policy.json")
    experiment = (
        policy if deterministic_only else f.sealed_read(root / "inference.json")
    )
    if (
        summary["experiment"] != experiment["artifact_sha256"]
        or (
            not deterministic_only and experiment["policy"] != policy["artifact_sha256"]
        )
        or policy["plan"] != plan["artifact_sha256"]
        or plan["screen"] != run.intake.SCREEN
    ):
        raise ValueError("Changed report inputs")
    parents = run.intake.source()[2]
    records = {}
    dest = root / "runtime" if deterministic_only else root
    with f._lock(root):
        for label, result in summary["parents"].items():
            if "abstained" in result:
                records[label] = result
                continue
            curves, metrics = _compare(
                root, parents[label], result, plan["parents"][label]
            )
            records[label] = {
                "diagnostic_only": result["diagnostic_only"],
                "primary": result["protected"]["arms"],
                "comparisons": metrics,
            }
            if label == "D32":
                chart.draw(curves, dest)
        return f.sealed_write(
            dest / "events.json",
            {
                "summary": summary["artifact_sha256"],
                "parents": records,
                "scope": (
                    "Best paired new proposals shown even if declined. "
                    "First start in figure."
                ),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.intake.ROOT)
    cli.add_argument("--deterministic-only", action="store_true")
    args = cli.parse_args()
    print(report(args.root, args.deterministic_only)["artifact_sha256"])
