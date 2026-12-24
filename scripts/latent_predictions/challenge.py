"""Choose a measurement for each hypothesis pair without any outcome reader."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import issue

from . import composition, first, fit, robust, selection, signatures
from . import measurement as m


def prepare(folder: Path, fit_pin: str, extra_pin: str, response_pin: str):
    """Bind every answer to its original prompt and every fit to its response."""
    method = design.method()
    d, _, routes, data = fit.inventory(folder, fit_pin, method)
    rec = ids.read(folder / "first_responses.json", response_pin)
    plan = ids.read(folder / "first_plan.json", rec["plan"])
    if plan["design"] != d or first.audit(folder, rec["plan"]) != response_pin:
        raise ValueError("Wrong hypothesis batch")
    extras = composition.read(folder, extra_pin, fit_pin, routes)["train"]
    models = {k: v[1] | {composition.FAMILY: extras[k]} for k, v in data.items()}
    _, public, _ = issue.packets(method, "train")
    choices = signatures.choose(routes, method, public, models, plan, rec["records"])
    return {
        "responses": response_pin,
        "plan": rec["plan"],
        "fits": fit_pin,
        "extra": extra_pin,
        "design": d,
        "mapping": plan["mapping"],
        "code": [
            ids.sha(Path(s.__file__)) for s in (signatures, robust, selection, m, issue)
        ],
        "module": ids.sha(Path(__file__)),
        **choices,
    }


def verify(folder: Path, pin: str):
    row = ids.read(folder / "challenges.json", pin)
    expected = prepare(folder, row["fits"], row["extra"], row["responses"])
    if row != expected | {ids.DIGEST: pin}:
        raise ValueError("Hypothesis comparison changed")
    return row


def run(folder: Path, fit_pin: str, extra_pin: str, response_pin: str):
    with _lock(folder):
        choices = prepare(folder, fit_pin, extra_pin, response_pin)
        return ids.write(folder / "challenges.json", choices)[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("fits")
    cli.add_argument("extra")
    cli.add_argument("responses")
    args = cli.parse_args()
    print(run(args.folder, args.fits, args.extra, args.responses))
