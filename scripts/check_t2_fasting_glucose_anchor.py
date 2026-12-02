"""Probe how the glucose recruitment threshold affects two frozen T2 models."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_sustained_glucose_drive as trial
from scripts import t2_sustained_glucose_drive as fits

ARMS = ("absorption_glucose", "secretion_combined")
ANCHORS = ("initial", "initial_or_fasting")


def replay(ep: dict, row: dict) -> dict:
    """Propagate a change in the K threshold through insulin and disposal."""
    family, drive = ep["family"], ep["drive"]
    if f"{family}_{drive}" not in ARMS or row["trajectory_id"] in ep["fit_ids"]:
        raise ValueError("Expected a separate event and a registered comparison model")
    ref, p = ep["reference"], ep["parameters"]
    inputs = trial.primary.prior.seq.forecast_inputs(row)
    f = fits.base._forcing(ref, [inputs], ref["substeps"])
    # Preserve forcing knots and integration resolution, retaining every solver knot.
    dense = fits._curves(family, drive, p, ref, replace(f, substeps=1))
    gp = dense[:, :, 0]
    stats = ref["normalizers"]
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]
    lag = fits.base.ode._lag
    zero = np.zeros_like(f.g0)
    m = lag(f.meal, zero, np.exp(p["log_tau_meal"]), f.dt)
    if family == "absorption":
        m = lag(m, zero, np.exp(p["log_tau_delay"]), f.dt)
    z = (gp - gm) / gs
    j = p["i_meal"] * m
    stimulus = j + p["i_glucose"] * z
    if family == "secretion":
        stimulus = lag(
            stimulus, p["i_glucose"] * z[:, 0], np.exp(p["log_tau_delay"]), f.dt
        )
    h = im + ins * (
        p["i_offset"] + p["i_egp"] * f.egp + p["i_infusion"] * f.infusion + stimulus
    )
    basal = ref["basal_level"] * np.exp(
        -np.maximum((ref["fasting_glucose"] - gp) / gs, 0)
    )
    anchors = (f.g0, np.maximum(f.g0, ref["fasting_glucose"]))
    out = {}
    for label, threshold in zip(ANCHORS, anchors, strict=True):
        k = ins * p["i_glucose"] * np.maximum((gp - threshold[:, None]) / gs, 0)
        target = np.maximum(basal + k + (ins * j if drive == "combined" else 0), h)
        insulin = lag(target, f.i0, np.exp(p["log_tau_insulin"]), f.dt)
        action = lag(
            (insulin - im) / ins, (f.i0 - im) / ins, np.exp(p["log_tau_action"]), f.dt
        )
        disposal = (
            um
            - stats["Uii"][0]
            + us
            * (
                p["d_offset"]
                + p["d_glucose"] * z
                + p["d_tissue"] * f.gt
                + p["d_action"] * action
            )
        )
        y = (gp, insulin, f.uii + np.maximum(0, disposal))
        out[label] = {
            n: a[0, :: f.substeps]
            for n, a in zip(fits.base.ode.TARGETS, y, strict=True)
        }
    for name, y in fits.predict(ep, inputs).items():
        np.testing.assert_allclose(out["initial"][name], y, atol=1e-10, rtol=1e-12)
    if np.max(out["initial_or_fasting"]["I"] - out["initial"]["I"]) > 1e-8:
        raise ValueError("Raising the positive glucose threshold increased insulin")
    return out


def run(root: Path) -> dict:
    """Inspect each selection and omitted event without changing earlier decisions."""
    plan, choices, summary = (
        sealed_read(root / f"{k}.json") for k in ("plan", "choices", "summary")
    )
    rows = trial.primary.prior.base.load_rows()
    if (
        summary["choices"] != choices["artifact_sha256"]
        or not summary["plan"] == choices["plan"] == plan["artifact_sha256"]
        or content_sha256(rows) != plan["training_sha256"]
        or trial.primary.prior.panels(set(rows)) != plan["panels"]
    ):
        raise ValueError("Changed training data or experiment")
    groups, cases = {}, {}
    for role in ("selection", "assessment"):
        for arm in ARMS:
            records = {k: {} for k in ANCHORS}
            details = {}
            for fold, split in plan["panels"].items():
                decision = sealed_read(root / "decisions" / f"{fold}.json")
                fit = sealed_read(root / "fits" / fold / f"{arm}.json")
                if (
                    decision["artifact_sha256"] != choices["decisions"][fold]
                    or fit["artifact_sha256"] != decision["endpoints"][arm]
                    or sorted(fit["value"]["fit_ids"]) != split["fit_ids"]
                ):
                    raise ValueError("Changed fit or selection receipt")
                for event in split[f"{role}_ids"]:
                    row = rows[event]
                    curves = replay(fit["value"], row)
                    if event in details:
                        raise ValueError("Repeated event in role")
                    details[event] = {
                        "fold": fold,
                        "Gfast": fit["value"]["reference"]["fasting_glucose"],
                        "Gp0": row["targets"]["Gp"][0],
                        "max_change": {
                            n: float(np.max(abs(y - curves["initial"][n])))
                            for n, y in curves["initial_or_fasting"].items()
                        },
                    }
                    if role == "assessment":
                        orig = sealed_read(root / "curves/omitted" / f"{event}.json")
                        if orig["inputs"] != {
                            "fold": fold,
                            "choices": choices["artifact_sha256"],
                            "event": event,
                        }:
                            raise ValueError("Changed omitted forecast")
                        for n, y in curves["initial"].items():
                            np.testing.assert_allclose(
                                y,
                                orig["value"]["predictions"][arm][n],
                                atol=1e-10,
                                rtol=1e-12,
                            )
                    for k, y in curves.items():
                        metric = trial.scores.measure(row, y, decision["variances"])
                        records[k][event] = metric
                        details[event][k] = {
                            "fasting": metric["fasting"],
                            "nmse": metric["nmse"],
                            "insulin_nmse": metric["target_nmse"]["I"],
                        }
            cases.setdefault(role, {})[arm] = details
            groups.setdefault(role, {})[arm] = {
                k: trial.scores.summarize(rows, records[k]) for k in ANCHORS
            }
    return sealed_write(
        root / "fasting-anchor-audit.json",
        {
            "summary": summary["artifact_sha256"],
            "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "arms": list(ARMS),
            "thresholds": ["Gp(0)", "max(Gp(0),Gfast)"],
            "groups": groups,
            "events": cases,
            "refitted": False,
            "selection_changed": False,
            "official_test_or_validation_used": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    print(run(parser.parse_args().root)["artifact_sha256"])
