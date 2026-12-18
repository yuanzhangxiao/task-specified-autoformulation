"""Choose among constrained C and D nominations without reading transfer or test."""

import argparse
import json
from pathlib import Path

from scripts.deg_blood import save
from scripts.deg_proposals import ROOT, proposals
from scripts.deg_slates import slates


def choose(models: dict, development: list, reduced: list) -> dict:
    """Match each nomination to a trained model. No numerical tuning here."""
    c, d = {}, {}
    for label, spec in models["C"].items():
        loss = spec["loss"]
        model = spec["selection"] if loss == "none" else loss
        power = 0 if loss == "none" else spec["power"]
        (i,) = (
            i
            for i, f in enumerate(development)
            if (f["model"], f["power"], f["tail"]) == (model, power, 95)
        )
        c[label] = i
    for label, spec in models["D"].items():
        target = (
            spec["closure"],
            spec["cycle"] == "variable",
            spec["fitness"] == "include",
        )
        (i,) = (
            i
            for i, f in enumerate(reduced)
            if (str(f["K"]), f["variable_cycle"], f["selection"]) == target
        )
        d[label] = i
    if not c or not d:
        raise ValueError("No eligible C or D proposal")
    best_c = min(c.values(), key=lambda i: development[i]["deviance"])
    cutoff = min(reduced[i]["validation_rmse"] for i in d.values()) + 0.01
    eligible = (i for i in d.values() if reduced[i]["validation_rmse"] <= cutoff)
    best_d = min(
        eligible,
        key=lambda i: (reduced[i]["dimension"], reduced[i]["validation_rmse"], i),
    )
    return {"C": c, "D": d, "winner_c": best_c, "winner_d": best_d}


def freeze(root: Path, provider: str) -> dict:
    slate = (
        slates(root / "slates") if provider == "codex" else proposals(root / "batch")
    )
    c = json.loads((root / "c" / "frozen.json").read_text())["fits"]
    d = json.loads((root / "d" / "locked.json").read_text())["models"]
    choices = choose(slate["models"], c, d)
    save(
        root / f"selection-{provider}.json",
        {
            "audit": slate["audit"],
            **choices,
            "c_fit": c[choices["winner_c"]],
            "d_fit": d[choices["winner_d"]],
        },
    )
    return choices


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--provider", choices=["codex", "aces"], default="codex")
    args = cli.parse_args()
    print(freeze(args.root, args.provider))
