"""Test whether decision rules depend on benchmark names or hypothesis wording.

Hold the model replies, predictions, links and numerical evidence fixed.
This can detect a deterministic dependence on labels. It cannot establish
that the language model interprets a different scientific task correctly.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.latent_predictions import first

from . import balance_models, catalog, library_trial, matched, open_trial, shortlist


def strip(claim: dict) -> dict:
    """Deliberately omit the name, interpretation and all other metadata."""
    return {k: claim[k] for k in first.VALUES}


def substitute(db: dict, plan: dict, answers: dict):
    """Replace all graph and role identifiers by anonymous sequential indices."""
    names = {n: f"r{i}" for i, n in enumerate(sorted(db["roles"]))}
    keys = {k: f"g{i}" for i, k in enumerate(sorted(db["mapping"]))}
    bare = {
        "mapping": {keys[k]: names[n] for k, n in plan["mapping"].items()},
        "slots": [
            s | {"role": names[s["role"]], "claim": strip(s["claim"])}
            for s in plan["slots"]
        ],
    }
    result = catalog.analyze(bare, answers)
    if result["library"] != db["library"] or result["roles"] != {
        names[n]: v for n, v in db["roles"].items()
    }:
        raise ValueError("Equations depend on claim metadata")
    for a, b in zip(db["slots"], result["slots"], strict=True):
        if a["offers"] != b["offers"] or a["restriction"] != b["restriction"]:
            raise ValueError("Different decision on same qualitative predictions")
    return result, names, keys


def blinded(rows: list, names: dict) -> list:
    """Recheck individual pairs, including incomplete responses."""
    out = []
    for r in rows:
        if r["prior"]:
            continue
        pair = {k: strip(v) for k, v in r["pair"].items()}
        if matched.result(pair) != matched.result(r["pair"]):
            raise ValueError("Pair verdict depends on description")
        out.append(
            {k: r[k] for k in ("prior", "arm", "seed", "mode")}
            | {"role": names[r["role"]], "pair": pair}
        )
    return out


def run(root: Path, catalogue: str, comparison: str, audit: str):
    db = catalog.read(root / "synthesis", catalogue)
    plan = ids.read(root / "family_plan.json", db["plan"])
    answers = ids.read(root / "family.json", db["answers"])["answers"]
    alt, roles, graphs = substitute(db, plan, answers)
    folder = root / "extended"
    rec = ids.read(folder / "scores.json", comparison)
    issued = ids.read(folder / "issued.json", rec["issued"])
    dec = ids.read(folder / "decisions.json", issued["choice"])
    setup = ids.read(folder / "plan.json", dec["plan"])
    if setup["code"] != library_trial.versions():
        raise ValueError("Scoring harness changed")
    study = ids.read(root / "relaxation/study.json", setup["study"])
    batch = ids.read(root / "balance_plan.json", study["plan"])
    loss = ids.read(root / "balance.json", study["answer"])
    fresh = balance_models.analyze(alt, batch["records"], loss["answers"])
    if fresh["offers"] != study["offers"] or fresh["roles"] != {
        roles[k]: v for k, v in study["roles"].items()
    }:
        raise ValueError("Different nonlinear decisions")
    opened = open_trial.whole(root, db, audit)
    original = open_trial.proposals(opened, db, study["library"])
    renamed = open_trial.proposals(opened, alt, fresh["library"])
    if original["library"] != renamed["library"] or renamed["groups"] != {
        roles[k]: v for k, v in original["groups"].items()
    }:
        raise ValueError("Different whole-rate offers")
    pairs = blinded(ids.read(root / "matched.json", setup["pairs"])["rows"], roles)
    prepared = shortlist.assign(alt, fresh, pairs)
    if prepared["library"] != setup["library"]:
        raise ValueError("Different library")
    decisions = 0
    for k, v in dec["rows"].items():
        options = prepared["groups"][alt["mapping"][graphs[k]]]
        result = shortlist.select(options, v["train"], v["choices"][0]["base"])
        if result != v["choices"]:
            raise ValueError("Different training decisions")
        decisions += len(result)
    counts = {
        "roles": len(roles),
        "graphs": len(graphs),
        "slots": len(alt["slots"]),
        "open": len(opened["offers"]),
        "loss": len(fresh["offers"]),
        "pairs": len(pairs),
        "selections": decisions,
    }
    print(counts)
    with _lock(root):
        return ids.write(
            root / "relabel.json",
            {
                "inputs": [catalogue, comparison, audit],
                "counts": counts,
                "code": ids.sha(Path(__file__)),
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for name in ("catalogue", "comparison", "audit"):
        cli.add_argument(name)
    print(run(**vars(cli.parse_args())))
