"""Two locked stages for a training-only comparison of independent sensors."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback.revise import record

from . import archive, bayes, decision, simulation
from .geometry import Instrument, Policy, norm
from .simulation import Experiment


def _check(
    d: dict,
    audits: dict,
    y: np.ndarray,
    unit: float,
    ix: list[int],
    version: str,
    config: Experiment,
    n_claims: int,
) -> tuple[dict, tuple]:
    """Measure both the best calibration and transfer from the separate pilot."""
    panel, traces = archive.assessment_data(d, audits, version, ix)
    ip = d["sampling"]["pilot"]
    sub = y[ix]
    maps = [decision.calibrate(x[ip], y[ip], x[ix]) for x in traces.values()]
    pred = np.array([m.prediction for m in maps])
    prior = bayes.centered_prior(pred, float(y[ip].mean()), unit)
    rule = config.rule(n_claims, unit)
    result = decision.clean(panel, sub, rule)
    best = np.linalg.lstsq(
        np.column_stack([np.ones(len(ix)), traces["proposed"][ix]]), sub, rcond=None
    )[0]
    out = {
        **result,
        "normalized_rms": {k: v / unit for k, v in result["rms"].items()},
        "df": panel.df.tolist(),
        "assessment_calibration": best.tolist(),
        "positions": len(ix),
        "transfer_rms": (norm(pred - sub) / np.sqrt(len(sub)) / unit).tolist(),
        "pilot_maps": [[m.intercept, *m.slopes] for m in maps],
        "pilot_residuals": [m.rms_pilot / unit for m in maps],
        "sensitivity": {
            str(tau): decision.clean(
                panel, sub, Policy(tau * unit, rule.alpha, rule.threshold)
            )["status"]
            for tau in config.sensitivity
        },
    }
    return out, (panel, prior, pred[0], sub)


def _trial(
    folder: Path,
    source_pin: str,
    draw_pin: str,
    args: tuple,
    device: Instrument,
    config: Experiment,
    n_claims: int,
    rule: Policy,
    r: int,
    verify: bool,
) -> dict:
    name = f"simulation_{r:03d}"
    path = folder / (name + ".json")
    expected = {"question": source_pin, "repeats": r, "random_design": draw_pin}
    if not verify and path.exists():
        # An intermediate receipt is reusable only for this locked question.
        # Release verification independently recomputes every trial.
        cached = ids.read(path, read_json(path)[ids.DIGEST])
        if any(cached[k] != v for k, v in expected.items()):
            raise ValueError("Different question on resume")
        return cached
    panel, prior, _, truth = args
    seed = [config.seed, int(draw_pin[:16], 16), r]
    errors = np.random.default_rng(seed).normal(size=(config.draws, panel.n))
    receipt = expected | {
        "seed": seed,
        **simulation.experiment(
            panel,
            prior,
            truth,
            device.effective(r),
            rule,
            errors,
            config.error(n_claims),
        ),
    }
    pin = record(folder, name, receipt, verify)
    return receipt | {ids.DIGEST: pin}


def _one(
    folder: Path,
    source_pin: str,
    d: dict,
    audits: dict,
    config: Experiment,
    n_claims: int,
    verify: bool,
) -> dict:
    sensor, status = archive.linked(d, audits)
    basic = {
        "study": source_pin,
        "design": d[ids.DIGEST],
        "status": status,
        "sensor": sensor,
    }
    if sensor is None:
        return basic
    groups = d["sampling"]
    s = next(iter(audits.values()))
    y = np.asarray(s["observations"][sensor], float)
    if y.shape != (sum(d["lengths"]),) or not np.isfinite(y).all():
        raise ValueError("Need the precommitted clean measurements")
    ip = groups["pilot"]
    unit = float(norm(y[ip] - y[ip].mean()) / np.sqrt(len(ip)))
    if np.ptp(y[ip]) == 0 or not 0 < unit < np.inf:
        return basic | {"status": "unusable_pilot"}
    config_info = {
        "unit": unit,
        "pilot_n": len(ip),
        "group_count": len(set(d["groups"])),
    }
    cases = groups["assessment"] | {"grid": {"indices": groups["complete"]}}
    details = {}
    primary = None
    for k, p in sorted(cases.items(), reverse=verify):
        if "indices" not in p:
            details[k] = p
            continue
        details[k] = {"fractions": p.get("fractions")}
        for v in archive.PARTS:
            try:
                clean, study_args = _check(
                    d, audits, y, unit, p["indices"], v, config, n_claims
                )
            except (ArithmeticError, ValueError) as exc:
                details[k][v] = {"status": "unusable_design", "reason": str(exc)}
                continue
            details[k][v] = clean
            if k == "2" and v == "refined" and not study_args[0].blockage:
                primary = study_args
    result = basic | config_info | {"panels": details}
    if primary is None:
        return result | {"status": "no_primary_panel"}
    panel, prior, pred, truth = primary
    device = Instrument(config.sd * unit)
    rule = config.rule(n_claims, unit)
    question = result | {
        "instrument": asdict(device),
        "policy": asdict(rule),
        "anticipated": simulation.design_summary(
            panel, prior, pred, device, rule, config
        ),
        "conditional": simulation.design_summary(
            panel, prior, truth, device, rule, config
        ),
        "method": "fixed_budget_synthetic_errors_only",
        "prior": asdict(bayes.prior_bounds(panel, prior, rule)),
    }
    question["prior"] = {k: v.tolist() for k, v in question["prior"].items()}
    pin = record(folder, "clean", question, verify)
    seed = ids.content_hash([d["groups"], ip, cases["2"]["indices"]])
    trials = [
        _trial(folder, pin, seed, primary, device, config, n_claims, rule, r, verify)
        for r in sorted(config.repeats, reverse=verify)
    ]
    return basic | {
        "clean": pin,
        "trials": {str(row["repeats"]): row[ids.DIGEST] for row in trials},
        "first_grid": {
            k: simulation.first(trials, k, config.power_goal)
            for k in ("posterior", "guard", "combined", "robust")
        },
    }


def run(
    source: Path, dest: Path, plan_pin: str, sensor_pin: str, *, verify: bool = False
) -> str:
    archive.disjoint(source, dest)
    design = ids.read(dest / "design.json", plan_pin)
    receipts = ids.read(source / "physical/manifest.json", sensor_pin)
    if (
        design["code"] != archive.files()
        or receipts["selection"] != design["training"]
        or receipts["interpretations"] != design["interpretations"]
    ):
        raise ValueError("Different pinned decisions or method")
    config = Experiment()
    size = len(design["cases"])
    header = {
        "design": plan_pin,
        "measurements": sensor_pin,
        "config": asdict(config),
        "code": {
            Path(f).name: ids.sha(Path(f)) for f in (__file__, simulation.__file__)
        },
        "claims": size,
    }
    with _lock(dest):
        pin = record(dest, "experiment", header, verify)
        output = {}
        for case in sorted(design["cases"], reverse=verify):
            folder = dest / "cases" / case
            d = ids.read(folder / "design.json", design["cases"][case])
            if d["packet"] != case:
                raise ValueError("Wrong case in roster")
            audits = {
                k: ids.read(
                    source / "physical/cases" / mode / case / "sensors.json",
                    receipts["mapping"][f"{mode}/{case}"],
                )
                for mode, k in sorted(d["pins"].items(), reverse=verify)
            }
            out = _one(folder, pin, d, audits, config, size, verify)
            output[case] = record(folder, "result", out, verify)
            print(case, out["status"], out.get("first_grid"), flush=True)
        return record(dest, "results", {"experiment": pin, "cases": output}, verify)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for command in ("design", "run"):
        parser = sub.add_parser(command)
        parser.add_argument("--source", type=Path, required=True)
        parser.add_argument("--dest", type=Path, required=True)
        parser.add_argument("--verify", action="store_true")
        pins = ("train", "interpret") if command == "design" else ("plan", "sensor")
        for name in pins:
            parser.add_argument("--" + name + "-pin", required=True)
    args = vars(p.parse_args())
    action = archive.commit if args.pop("stage") == "design" else run
    print(action(**args))


if __name__ == "__main__":
    main()
