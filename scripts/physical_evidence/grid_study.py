"""Secondary check of time coverage after the fixed-panel experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback.revise import record

from . import archive, coverage, decision, simulation, study
from .geometry import norm

SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def residual_profile(
    times: list[np.ndarray],
    observations: np.ndarray,
    prediction: np.ndarray,
    unit: float,
) -> dict:
    """Distribute all squared error across ten equal intervals of elapsed time."""
    elapsed = np.concatenate(times)
    bins = np.clip(np.floor(10 * elapsed + 1e-10).astype(int), 0, 9)
    error = (prediction - observations) / unit
    sums = np.bincount(bins, weights=error**2, minlength=10)
    share = sums / sums.sum() if sums.sum() else np.zeros(10)
    peak = int(np.argmax(abs(error)))
    return {
        "proportions": share.tolist(),
        "worst_in_bin": [
            float(np.max(abs(error[bins == k]), initial=0)) for k in range(10)
        ],
        "max_absolute_error": float(abs(error[peak])),
        "max_fraction": float(elapsed[peak]),
        "max_index": peak,
    }


def extend(
    times: list[np.ndarray],
    d: dict,
    audits: dict,
    question: dict,
    config: simulation.Experiment,
    count: int,
) -> dict:
    """Only audit the smoothness assumption after computing all design locations."""
    ix = d["sampling"]["complete"]
    ip = d["sampling"]["pilot"]
    panel, traces = archive.assessment_data(d, audits, "refined", ix)
    if panel.blockage:
        return {"status": panel.blockage}
    s = next(iter(audits.values()))
    y = np.asarray(s["observations"][question["sensor"]], float)
    scale = question["unit"]
    target = traces["proposed"]
    ref = decision.calibrate(target[ip], y[ip], target[ix]).prediction
    full = decision.calibrate(target[ix], y[ix], target[ix]).prediction
    observed = y[ix]
    rule = config.rule(count, scale)
    schedules = [coverage.grid(times, size) for size in SIZES]
    cap = coverage.curvature(times, observed - ref)
    results = []
    for size, design in zip(SIZES, schedules, strict=True):
        sub = observed[design.measured]
        check = design.assess(panel, ref, sub, rule, cap=cap, sd=0.0)
        interpolated = design.extend(ref, sub)
        error = float(norm(interpolated - observed) / np.sqrt(len(observed)))
        if error > check["radius"] + 1e-10 * scale:
            raise ArithmeticError("Incomplete interpolation enclosure")
        if (
            check["status"] == "inside"
            and decision.clean(panel, observed, rule)["status"]
            != "within_and_separated"
        ):
            raise ArithmeticError("Unsound whole-grid transfer")
        # No regularity assumption is needed to rule out a good global fit
        # if the observed subset alone has exhausted the total error budget.
        z = target[ix][design.measured]
        measured_fit = decision.calibrate(z, sub, z)
        minimum = measured_fit.rms_pilot * np.sqrt(len(z) / len(observed))
        results.append(
            {
                "intervals": size,
                "measured": len(sub),
                "actual_interpolation_rms": error / scale,
                "subset_lower": float(minimum / scale),
                **check,
            }
        )
    # A one-site spike can escape the proposed span only at these sites.
    vulnerable = int(((panel.spaces[0].u ** 2).sum(axis=1) < 1 - 1e-10).sum())
    return {
        "status": "diagnostic",
        "variable_sites": vulnerable,
        "positions": panel.n,
        "needed_without_regularities": coverage.necessary_sites(
            vulnerable, rule.alpha, config.power_goal
        ),
        "retrospective_curvature": cap,
        "cap_in_pilot_units": cap / scale,
        "pilot": residual_profile(times, observed, ref, scale),
        "recalibrated": residual_profile(times, observed, full, scale),
        "interpolation": results,
        "first_if_external_bound_known": next(
            (c for c in results if c["status"] != "unresolved"), None
        ),
        "first_unconditional_failure": next(
            (c["measured"] for c in results if c["subset_lower"] >= config.tolerance),
            None,
        ),
    }


def records(source: Path, dest: Path, pin: str, *, reverse: bool = False):
    """Load just the committed public training inputs and extra sensor readings."""
    results = ids.read(dest / "results.json", pin)
    info = ids.read(dest / "experiment.json", results["experiment"])
    config = simulation.Experiment()
    design = ids.read(dest / "design.json", info["design"])
    train = ids.read(source / "training/lock.json", design["training"])
    entry = ids.read(source / "entry/manifest.json", train["manifest"])
    receipts = ids.read(source / "physical/manifest.json", info["measurements"])
    if (
        design["code"] != archive.files()
        or info["code"]
        != {
            Path(p).name: ids.sha(Path(p))
            for p in (study.__file__, simulation.__file__)
        }
        or sorted(design["cases"]) != sorted(results["cases"])
        or ids.content_hash(info["config"]) != ids.content_hash(asdict(config))
    ):
        raise ValueError("Different assessment procedure")
    for case, p in sorted(results["cases"].items(), reverse=reverse):
        folder = dest / "cases" / case
        d = ids.read(folder / "design.json", design["cases"][case])
        r = ids.read(folder / "result.json", p)
        presentation = entry["cases"][case]
        if "clean" not in r:
            yield case, presentation["system"], r, d, None
            continue
        clean = ids.read(folder / "clean.json", r["clean"])
        audits = {
            stamp: ids.read(
                source / "physical/cases" / name / case / "sensors.json",
                receipts["mapping"][f"{name}/{case}"],
            )
            for name, stamp in d["pins"].items()
        }
        if archive.linked(d, audits)[0] != r["sensor"]:
            raise ValueError("Inconsistent measurement identities")
        file = source / "entry/inputs" / case / "train.json"
        condition = presentation["conditions"][design["primary"]]
        if ids.sha(file) != condition["training"]["train.json"]:
            raise ValueError("Different training grid")
        split = read_seal(file)
        if (
            split["name"] != "train"
            or [v["trajectory_id"] for v in split["rows"]] != d["events"]
        ):
            raise ValueError("Unexpected training events")
        before = [np.array(row["time"], float) for row in split["rows"]]
        groups = d["groups"]
        first = set(d["sampling"]["complete"])
        starts = np.cumsum([0, *d["lengths"][:-1]])
        keys = sorted(groups[i] for i, x in enumerate(starts) if int(x) in first)
        clocks = [before[groups.index(key)] for key in keys]
        times = [(t - t[0]) / (t[-1] - t[0]) for t in clocks]
        sims = {
            int(i): ids.read(folder / f"simulation_{int(i):03d}.json", sha)
            for i, sha in r["trials"].items()
        }
        yield case, presentation["system"], r, d, (times, clean, audits, sims)


def run(source: Path, dest: Path, pin: str, *, verify: bool = False) -> str:
    archive.disjoint(source, dest)
    config = simulation.Experiment()
    count = len(ids.read(dest / "results.json", pin)["cases"])
    with _lock(dest):
        body = {
            "assessment": pin,
            "method": {
                Path(p).name: ids.sha(Path(p)) for p in (__file__, coverage.__file__)
            },
        }
        output = {}
        for case, _, r, d, extra in records(source, dest, pin, reverse=verify):
            item = {"status": r["status"]}
            if extra:
                times, clean, audits, _ = extra
                item = extend(times, d, audits, clean, config, count)
            output[case] = record(
                dest / "cases" / case, "coverage", body | item, verify
            )
        return record(dest, "coverage", body | {"cases": output}, verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "dest"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
