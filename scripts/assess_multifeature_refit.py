"""Require independent replay, shape preservation and two reliable training fits."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import multifeature_assessment as audit
from autoformalism.research.feature_refit import POLICY, _square
from autoformalism.staged_topology import content_hash
from scripts import assess_local_peak as old
from scripts import challenge_multifeature_timing as retry
from scripts import report_feature_refit as previous
from scripts import run_multifeature_refit as pilot
from scripts.run_public_cstr_discovery import checkpoint

MARGIN = 1e-4


def _contrast_slacks(diff, signal, peak):
    """Reserve relative headroom in search only. Replay uses the original policy."""
    for v, scale, metric in (
        (diff, np.mean(signal**2), "max_relative_rmse"),
        (diff[peak : peak + 1], signal[peak] ** 2, "max_relative_peak_error"),
    ):
        slack = -_square(v) / (scale * (POLICY[metric] * (1 - MARGIN)) ** 2)
        slack[0] += 1
        yield slack


class _Interior(retry.TimingChallenge):
    """Reoptimize an endpoint that failed the independent input contrast."""

    def __init__(self, obj, original, mode):
        super().__init__(obj, original, timed=mode == "timed")
        self.gap = mode == "gap"

    def evaluate(self, z, derivatives=False):
        if self.gap:
            errors, features, matrix = super().evaluate(z, derivatives)
        else:
            errors, features, matrix = pilot.joint.JointSearch.evaluate(
                self, z, derivatives
            )
        stricter = []
        for j, on, off, peak in self.contrasts:
            signal = (self.e.obs[j, on] - self.e.obs[j, off]) / self.e.scale[j]
            stricter.extend(
                _contrast_slacks(errors[j, on] - errors[j, off], signal, peak)
            )
        return errors, features, np.vstack([matrix, *stricter])


def _continue(case, mode, parameters, screen):
    inputs, prior = case
    search = pilot.original.source.runner.search
    obj = search.prepare(*inputs, search.SETTINGS["seed"])
    obj.engine.set_resolution(prior["fit"]["rk4_substeps"])
    model = _Interior(obj, prior["fit"]["parameters"], mode)
    pilot.recovery._roundoff(model)
    pilot.recovery.rescale(model, screen)
    return pilot._stage(model, parameters)


def _review(key, case, shots):
    """Independently replay all saved endpoints, including the previous challenger."""
    inputs, prior = case
    search = pilot.original.source.runner.search
    e = search.prepare(*inputs, search.SETTINGS["seed"]).engine
    e.set_resolution(prior["fit"]["rk4_substeps"])
    _, base = e.replay({"parameters": prior["fit"]["parameters"]})
    meals = pilot.joint.windows(e.train, base["curves"])
    reports = {}
    for mode, results in shots.items():
        attempts = {}
        for start, s in results.items():
            terminal = None
            if s["success"] and s["terminal"] is not None:
                terminal = {"parameters": s["terminal"]}
                e.replay(terminal)
            attempts[start] = s | {
                "terminal": terminal,
                "stop": s["stop"] if s["success"] else "solver_limit",
            }
        report = old._review(inputs, prior, attempts)
        for start, b in report["branches"].items():
            b["solver_message"] = results[start]["stop"]
            if b.get("nmse") is None:
                continue
            _, data = e.replay({"parameters": results[start]["parameters"]})
            b["parameters"] = results[start]["parameters"]
            b["shape"] = audit.audit(meals, data["curves"], base["nmse"], data["nmse"])
        # The old timing-only check is diagnostic. Promotion uses all guards.
        report["timing_supported"] = report.pop("supported")
        reports[mode] = report
    controls = {}
    for start in pilot.pilot.STARTS:
        _, control = e.replay({"parameters": retry.old_point(key, start)})
        controls[start] = audit.audit(
            meals, control["curves"], base["nmse"], control["nmse"]
        )
    return {"trials": reports, "previous_timing_only": controls}


def _job(args):
    root, plan, key, case, shots = args
    initial = checkpoint(
        root / "initial",
        key,
        content_hash([plan, key]),
        partial(_review, key, case, shots),
    )
    updated = {}
    for mode, report in initial["trials"].items():
        for start, b in report["branches"].items():
            if (
                b.get("changed_input_passed") is not False
                or b["reasons"]
                or not b["attempt"]["terminal_matches"]
            ):
                continue
            label = f"{key}-{mode}-{start}"
            source = sealed_read(root.parent / "search.json")
            original_label = f"{key}-shape-{start}"
            original = pilot.pilot.receipt(root.parent, source, original_label)
            screen = sealed_read(root.parent / "screen" / f"{original_label}.json")[
                "result"
            ]
            if content_hash(screen) != original["screen"]:
                raise ValueError("Changed sensitivity diagnostics")
            updated.setdefault(mode, dict(shots[mode]))[start] = checkpoint(
                root / "continued",
                label,
                content_hash([plan, label, screen]),
                partial(_continue, case, mode, b["parameters"], screen),
            )
    if not updated:
        return key, initial
    final = checkpoint(
        root / "review",
        key,
        content_hash([plan, key, updated]),
        partial(_review, key, case, updated),
    )
    return key, initial | {"trials": initial["trials"] | final["trials"]}


def _feedback(reports):
    result = audit.recommend(reports)
    details = []
    request = None
    # JSON checkpoints sort object keys. Keep evidence arrays in a stable
    # order across fresh, partially resumed and fully resumed runs.
    for label, report in sorted(reports.items()):
        branches = [b for _, b in sorted(report["branches"].items())]
        if (
            not report["paired_stop"]
            or set(report["branches"]) != {"retained", "slower"}
            or not all(
                b["passed"] and b["regressions"] == [] and b.get("shape")
                for b in branches
            )
        ):
            continue
        records = [b["shape"]["events"] for b in branches]
        for key, row in sorted(records[0].items()):
            before = row["original"]
            if abs(before["timing_error"]) <= pilot.joint.POLICY["max_timing_minutes"]:
                continue
            after = [b[key]["new"] for b in records]
            if any(a["peak_issue"] for a in after):
                continue
            detail = {
                "source": label,
                "event": key,
                "dose": row["group"],
                "observed_min": before["observed_min"],
                "peak_minutes": [a["peak_min"] for a in after],
                "peak_heights": [a["peak_height"] for a in after],
                "observed_height": before["observed_height"],
                "window_minutes": before["window_minutes"],
                "observed_changes": before["observed_changes"],
                "predicted_changes": [a["predicted_changes"] for a in after],
                "diagnostic_only": [a["diagnostic_only"] for a in after],
                "persistent_early": all(
                    a["timing_error"] < -row["allowed_minutes"] for a in after
                ),
                "rise_worse": all(
                    a["rmse"]["rise"] > before["rmse"]["rise"] for a in after
                ),
                "fall_worse": all(
                    a["rmse"]["fall"] > before["rmse"]["fall"] for a in after
                ),
            }
            details.append(detail)
    if (
        result["choice"] is None
        and details
        and all(d["persistent_early"] for d in details)
    ):
        d = details[0]
        if all(
            (a["event"], a["observed_min"]) == (d["event"], d["observed_min"])
            for a in details
        ):
            times = [t for a in details for t in a["peak_minutes"]]
            result["text"] += (
                f" On {d['event']} paired fits peak at minutes {min(times):g} to "
                f"{max(times):g}, versus {d['observed_min']:g} observed."
            )
            for i, change in enumerate(d["observed_changes"]):
                values = [v[i] for a in details for v in a["predicted_changes"]]
                left, right = d["window_minutes"][i : i + 2]
                result["text"] += (
                    f" From minute {left:g} to {right:g} insulin changes by "
                    f"{change:+.1f} pmol/L in observations and by "
                    f"{min(values):+.1f} to {max(values):+.1f} in paired fits."
                )
            required = {
                label for label in reports if label.endswith(("-shape", "-gap"))
            }
            if (
                {"parent-shape", "parent-gap"} <= required
                and required <= {a["source"] for a in details}
                and d["observed_changes"][0] > 0
                and all(v[0] < 0 for a in details for v in a["predicted_changes"])
            ):
                request = {
                    "action": "request_alternative_hypothesis",
                    "target": "I",
                    "event": d["event"],
                    "scope": "localized_training_discrepancy",
                    "preserve": ["peak_height", "smaller_meals", "input_response"],
                }
                result["text"] += (
                    " Test whether a shared response can sustain the rise through the "
                    "observed peak while preserving its height and the smaller meals."
                )
    return result | {"verified_pairs": details, "proposal_request": request}


def run(root: Path, workers: int):
    source = retry.run(root, workers)
    root = root / "assessment"
    with _lock(root):
        cases = pilot.intake()
        code = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (Path(__file__), Path(audit.__file__), Path(old.__file__))
        }
        plan = sealed_write(
            root / "review-plan.json",
            {
                "results": source["artifact_sha256"],
                "code": code,
                "contrast_margin": MARGIN,
            },
        )
        tasks = []
        for key, (case, starts) in cases.items():
            shots = {
                mode: {s: source["runs"][f"{key}-{mode}-{s}"] for s in starts}
                for mode in (*pilot.MODES, "gap")
            }
            tasks.append((root, plan, key, case, shots))
        with ProcessPoolExecutor(workers) as pool:
            results = dict(pool.map(_job, tasks))
        recommendations = {}
        for name in sorted({k.rsplit("-", 1)[0] for k in cases}):
            reports = {
                f"{key.rsplit('-', 1)[1]}-{mode}": report
                for key, r in results.items()
                if key.rsplit("-", 1)[0] == name
                for mode, report in r["trials"].items()
            }
            recommendations[name] = _feedback(reports)
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "results": results,
                "feedback": recommendations,
            },
        )


def plot_inputs(root=pilot.ROOT):
    """Always plot the retained start of the shape objective, regardless of rank."""
    summary = sealed_read(root / "assessment" / "summary.json")
    plan = sealed_read(root / "assessment" / "review-plan.json")
    source = sealed_read(root / "challenge" / "results.json")
    if (
        summary["plan"] != plan["artifact_sha256"]
        or plan["results"] != source["artifact_sha256"]
    ):
        raise ValueError("Mismatched results")
    cases = pilot.intake()
    parent = f"{previous.KEY}-parent"
    edited = f"{previous.KEY}-edited"
    case = cases[parent][0]
    revised = cases[edited][0]

    def point(k):
        b = summary["results"][k]["trials"]["shape"]["branches"]["retained"]
        if not b["passed"] or not b["attempt"]["terminal_matches"]:
            raise ValueError("Unresolved plot branch")
        return b["parameters"]

    return {
        "Original": previous._curves(case, case[1]["fit"]["parameters"]),
        "Timing": previous._curves(revised, retry.old_point(edited, "retained")),
        "Refitted": previous._curves(case, point(parent)),
        "With curvature": previous._curves(revised, point(edited)),
    }, case[1]["branches"][0]["timing"]["events"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    summary = run(args.root, args.workers)
    for name, record in summary["feedback"].items():
        print(name, record["action"], record["text"])
    print(summary["artifact_sha256"])
