"""Freeze a T2 meal model on all training events for a future forecast evaluation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_revision_policy as experiment
from scripts import t2_meal_forecast_metrics as metrics
from scripts import t2_meal_revision_fits as fits


def plurality(choice: dict, families: tuple[str, ...]) -> tuple[str, dict]:
    """Each frozen revision selection casts one vote, with lexical ties."""
    votes = {}
    for episode in choice["episodes"]:
        name = episode["episode"]
        arm = episode["arms"]["revision"]
        fit = arm["fit"]
        if name in votes or fit is None or fit not in arm["candidates"]:
            raise ValueError(
                "Require distinct episodes and a selected revision endpoint"
            )
        family, sep, start = fit.rpartition("-start")
        if (
            not sep
            or not start.isdigit()
            or family not in families
            or arm["candidates"][fit]["score"] is None
        ):
            raise ValueError("Invalid revision selection")
        votes[name] = family
    if set(votes) != {"AB-C", "AB-D", "CD-A", "CD-B"}:
        raise ValueError("Require all four registered selections")
    counts = Counter(votes.values())
    return min(counts, key=lambda k: (-counts[k], k)), votes


def equations(family: str) -> dict:
    """Map a fitted parameter vector to the equations in the numerical constructor."""
    drive = {
        "parent": "m",
        "delay": "M",
        "delay2": "N",
        "recovery": "m",
        "saturation": "m/(1 + m/exp(log_meal_half))",
    }[family]
    extra = " + i_glucose*z(Gp)" if family == "recovery" else ""
    ode = {
        "M": "tau_meal*dM/dt = m - M",
        "Gp": "tau_glucose*dGp/dt = pos(mean_Gp + sd_Gp*(g_offset + g_tissue*z(Gt) + "
        "g_egp*z(EGP) + g_meal*M)) - Gp",
        "I": "tau_insulin*dI/dt = pos(mean_I + sd_I*(i_offset + i_egp*z(EGP) + "
        "i_meal*meal_I + i_infusion*v" + extra + ")) - I",
        "A": "tau_action*dA/dt = z(I) - A",
    }
    initials = {"M": "0", "Gp": "observed Gp(0)", "I": "observed I(0)", "A": "z(I(0))"}
    if family == "delay2":
        ode["N"] = "tau_meal*dN/dt = M - N"
        initials["N"] = "0"
    return {
        "definitions": {
            "z(X)": "(X - mean_X)/sd_X",
            "pos(x)": "max(x,0)",
            "tau_X": "exp(log_tau_X) minutes",
            "m": "meal_rate_g_per_min/sd_meal_rate_g_per_min",
            "v": "insulin_pmol_per_kg_min/sd_insulin_pmol_per_kg_min",
            "meal_I": drive,
            "mean_sd": "endpoint.normalizers[channel] = [mean, sd]",
        },
        "differential": ode,
        "initials": initials,
        "algebraic": {
            "U": "Uii + pos(mean_U - mean_Uii + sd_U*(d_offset + d_glucose*z(Gp) + "
            "d_tissue*z(Gt) + d_action*A))",
        },
        "solver": "scripts.t2_meal_revision_fits.predict(endpoint, row)",
    }


def export(root: Path, rows: dict, engine=fits) -> dict:
    """Refit the selection plurality, then replay only the sixteen fitting events."""
    plan = sealed_read(root / "plan.json")
    choice = sealed_read(root / "choices.json")
    if choice["plan_sha256"] != plan["artifact_sha256"]:
        raise ValueError("Selection/model-building plan digest differs")
    if plan["training_sha256"] != content_sha256(rows) or (
        sorted(rows) != [f"train_{i:03d}" for i in range(16)]
    ):
        raise ValueError("Require the original sixteen public training trajectories")
    engine_file = Path(engine.__file__)
    if plan["code"].get(engine_file.name) != experiment._hash(engine_file):
        raise ValueError("Equation constructor differs from the comparison")
    family, votes = plurality(choice, engine.FAMILIES)
    destination = root / "deployment"
    with _lock(destination):
        rule = sealed_write(
            destination / "plan.json",
            {
                "protocol": "t2-all-training-selection-plurality-1",
                "family": family,
                "votes": votes,
                "rule": "plurality of four revision-arm selections, lexical ties",
                "start": 0,
                "budget": 1200,
                "training_sha256": plan["training_sha256"],
                "selection_sha256": choice["artifact_sha256"],
                "code_sha256": experiment._hash(Path(__file__)),
                "constructor_sha256": experiment._hash(engine_file),
                "comparison_budget": False,
            },
        )
        all_rows = [rows[key] for key in sorted(rows)]
        receipt = experiment._endpoint(
            destination / "fit.json",
            all_rows,
            family,
            0,
            1200,
            engine,
            rule["artifact_sha256"],
        )
        endpoint = receipt["endpoint"]
        if not endpoint["qualified"]:
            raise ValueError("All-training refit did not qualify")
        variances = {
            n: float(
                np.var(np.concatenate([np.asarray(r["targets"][n]) for r in all_rows]))
            )
            for n in metrics.TARGETS
        }
        scored, _, failures = experiment._score(endpoint, all_rows, variances, engine)
        if failures:
            raise ValueError(f"All-training replay failed on {sorted(failures)}")
        diagnostic = sealed_write(
            destination / "training.json",
            {
                "fit_sha256": receipt["artifact_sha256"],
                "scope": "in_sample",
                "events": scored,
                "summary": metrics.summarize_events(scored),
            },
        )
        return sealed_write(
            destination / "model.json",
            {
                "plan_sha256": rule["artifact_sha256"],
                "fit_sha256": receipt["artifact_sha256"],
                "training_diagnostic_sha256": diagnostic["artifact_sha256"],
                "votes": votes,
                "endpoint": endpoint,
                "equations": equations(family),
                "constructor_file": "scripts/t2_meal_revision_fits.py",
                "constructor_sha256": rule["constructor_sha256"],
                "stage": "all-training refit awaiting prospective forecast evaluation",
                "official_validation_accessed": False,
                "test_accessed": False,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=experiment.DEFAULT)
    args = parser.parse_args()
    model = export(args.root, fits.load_rows())
    print(
        json.dumps(
            {
                "path": str(args.root / "deployment/model.json"),
                "family": model["endpoint"]["family"],
                "votes": model["votes"],
                "training_nmse": model["endpoint"]["training_nmse"],
                "sha256": model["artifact_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
