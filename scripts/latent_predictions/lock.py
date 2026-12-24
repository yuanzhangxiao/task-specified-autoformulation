"""Bind one pair of response archives to the precommitted training choices."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import issue, worker

from . import direct, fit, measurement, selection, stage


def code() -> dict:
    return {
        "plan": ids.sha(
            stage.PROTOCOL.with_name("PHASE_C_LATENT_PREDICTIONS_SELECTION.md")
        ),
        "source": {
            m.__name__: ids.sha(Path(m.__file__))
            for m in (selection, measurement, issue, direct)
        },
        "locking": ids.sha(Path(__file__)),
    }


def receipts(folder: Path, design_id: str, pins: dict) -> dict:
    """Rebuild each response ledger. Never combine answers across conditions."""
    if pins.keys() != {"primary", "direct"}:
        raise ValueError("Both registered decoding conditions required")
    if stage.audit(folder, design_id) != pins["primary"]:
        raise ValueError("Different primary receipts")
    plan = direct.joined(folder, design_id)
    extra = ids.read(folder / "direct.json", pins["direct"])
    if (
        extra["design"] != design_id
        or extra["mode"] != "direct"
        or extra["plan"] != worker.digest(plan)
        or extra["records"] != direct.replies(folder / "jobs/direct", plan)
    ):
        raise ValueError("Different matched control")
    main = ids.read(folder / "answers.json", pins["primary"])
    return {"primary": main["records"], "direct": extra["records"]}


def prepare(folder: Path, fit_pin: str, pins: dict, method: dict):
    """Select features before any outcome is available to the scorer."""
    d, head, routes, trials = fit.inventory(folder, fit_pin, method)
    records = receipts(folder, d, pins)
    index, public, _ = issue.packets(method, "train")
    models = {k: bundle for k, (_, bundle) in trials.items()}
    tests = selection.decide(method, public, head["mapping"], routes, models, records)
    return {
        "code": code(),
        "fits": fit_pin,
        "design": d,
        "answers": pins,
        "training": index[ids.DIGEST],
        **tests,
    }


def verify(folder: Path, pin: str, method: dict) -> dict:
    """Fail closed on a swapped prediction, altered code, or altered training input."""
    value = ids.read(folder / "choices.json", pin)
    expected = prepare(folder, value["fits"], value["answers"], method)
    if ids.check(expected | {ids.DIGEST: pin}, pin) != value:
        raise ValueError("Unregistered training decision")
    return value


def run(folder: Path, fit_pin: str, pins: dict) -> str:
    with _lock(folder):
        result = prepare(folder, fit_pin, pins, design.method())
        return ids.write(folder / "choices.json", result)[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("fits")
    cli.add_argument("primary")
    cli.add_argument("direct")
    args = cli.parse_args()
    print(run(args.folder, args.fits, {"primary": args.primary, "direct": args.direct}))
