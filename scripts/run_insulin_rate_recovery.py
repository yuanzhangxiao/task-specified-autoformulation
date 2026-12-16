"""Audit T2-hard 01 on training data and challenge both saved protections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import insulin_rate_recovery as recovery
from autoformalism.research.insulin_rate_exclusion import certify
from autoformalism.research.insulin_rate_profile import LABEL, Profile
from autoformalism.staged_topology import content_hash
from scripts import continue_pooled_pair, run_public_cstr_discovery

STARTS = ((0.012, 0.056), (0.056, 0.012))
OBJECTIVES = ("pooled", "dose", "compromise")
LIMITS = ((660.0, 0.625), (760.0, 0.501))


def _plan(pin):
    return {
        "protocol": "insulin-rate-recovery-1",
        "training_only": True,
        "label": LABEL,
        "receipt": pin,
        "runtime": _runtime(),
        "source": _source_identity(),
        "scripts": content_hash(
            [
                Path(p).read_text()
                for p in (
                    __file__,
                    continue_pooled_pair.__file__,
                    run_public_cstr_discovery.__file__,
                )
            ]
        ),
        "starts": [list(x) for x in STARTS],
        "objectives": list(OBJECTIVES),
        "ceilings": [list(x) for x in LIMITS],
        "search": recovery.BUDGET,
        "confirmation": recovery.CONFIRM,
    }


def run(source: Path, previous: Path, root: Path) -> dict:
    """Resume at a profile, enclosure, or joint fitting pass."""
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in (source, previous)
    ):
        raise ValueError("Use a separate destination for this study")
    e, _, record, pin = continue_pooled_pair._load(source, previous, LABEL)
    study = Profile.from_training(e, record)
    recovery.verify(e, record, study)
    with _lock(root):
        identity = _plan(pin)
        plan = sealed_write(root / "plan.json", identity)

        def save(name, key, compute):
            print(name, flush=True)
            upstream = content_hash([plan["artifact_sha256"], name, key])
            return run_public_cstr_discovery.checkpoint(
                root / "checkpoints", name, upstream, compute
            )

        bounds = [
            save(
                f"certificate-{i}",
                [tail, wave],
                lambda t=tail, w=wave: certify(
                    study, record["before"], tail_limit=t, wave_limit=w
                ),
            )
            for i, (tail, wave) in enumerate(LIMITS)
        ]
        for item in bounds:
            item["meal_nmse_at_norm_limit"] = item["meal_tail_norm_limit"] ** 2 / (
                300 * study.sd**2
            )
        profiles = []
        for i, x in enumerate(STARTS):
            fits = {
                name: save(
                    f"{name}-{i}",
                    list(x),
                    lambda name=name, x=x: study.optimize(x, name),
                )
                for name in OBJECTIVES
            }
            profiles.append(fits)

        def pair(prefix, fraction):
            trials = []
            for i, fits in enumerate(profiles):
                rates = np.array(fits["compromise"]["rates"])
                # Keep the two distinct directions. Shrink the step in log rates
                # to give SQP a second opportunity nearer the feasible set.
                if fraction < 1:
                    rates = study.rates * (rates / study.rates) ** fraction
                start = recovery.seed(study, rates)

                def stage(name, key, compute):
                    return save(f"{prefix}-{name}", key, compute)

                trial = recovery.recover(e, record, i, start, stage)
                trials.append(trial)
                sealed_write(
                    root / f"{prefix}-{i}.json",
                    {"plan": plan["artifact_sha256"], "start": start, "result": trial},
                )
            return recovery.report(e, record, trials)

        wide = pair("wide", 1.0)
        report = pair("near", 0.125)
        if _plan(pin) != identity:
            raise ValueError("Changed recovery source")
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "training_only": True,
                "label": LABEL,
                "fixed_rates": study.solve(*study.rates),
                "relaxed_profiles": profiles,
                "certificates": bounds,
                "wide": wide,
                "protected": report,
                "incumbent_replaced": False,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "previous", "root"):
        parser.add_argument("--" + arg, type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    print(
        json.dumps(
            {
                "summary": result["artifact_sha256"],
                "checks": result["protected"]["checks"],
            }
        )
    )
