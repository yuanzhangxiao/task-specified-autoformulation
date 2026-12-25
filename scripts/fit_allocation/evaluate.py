"""Only a locked, replayed set of forecasts can reach the outcome arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records as r
from scripts.transfer_hybrid import score

from . import issue, study


def evaluate(data: Path, dest: Path, issued: str) -> str:
    forecast = issue.verify(data, dest, issued)
    registry, book = study.checked(data, dest, forecast["allocation"])
    custody = ids.read(data / "vault" / "key.json", book["custody"])["labels"]
    ids.exact(custody, set(book["cases"]))
    cases = {}
    for key, spec in sorted(book["cases"].items()):
        fitted = ids.read(dest / "allocation" / (key + ".json"), registry["cases"][key])
        origin = forecast["cases"][key]
        models = sorted(fitted["models"])
        preds = r.load(
            dest / "forecasts" / (key + ".npz"),
            origin["arrays"],
            *["p" + k for k in models],
        )
        sample = r.training(data, key, spec)
        if fitted["variance"] != float(np.var(sample.full.y)):
            raise ValueError("Wrong reference variance")
        (answer,) = r.load(data / "vault" / (key + ".npz"), spec["answers"], "y")
        cases[key] = {
            "scores": {
                k: score.loss(answer, p, fitted["variance"])
                for k, p in zip(models, preds, strict=True)
            },
            "label": {k: v for k, v in custody[key].items() if k != "generator"},
        }
    return ids.write(
        dest / "assessment.json",
        {
            "forecast": issued,
            "inputs": registry["design"],
            "sources": r.sources("score") | {"assessment": ids.sha(Path(__file__))},
            "cases": cases,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("issued")
    a = cli.parse_args()
    print(evaluate(a.data, a.dest, a.issued))
