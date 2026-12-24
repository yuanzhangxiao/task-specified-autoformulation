"""Commit all selections and observables using training alone."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import issue
from scripts.latent_predictions import (
    composition,
    evaluate,
    measurement,
    robust,
    selection,
    signatures,
)

from . import catalog, evidence, refit


def route(
    data: dict,
    role: str,
    link: dict,
    task: dict,
    public: dict,
    observations: list,
    models: dict,
) -> dict:
    """Preselect every old pair so incoming treatments have identical evidence."""
    if public["split"] != "train" or any(
        e.get("split", "train") != "train"
        or e["trajectory_id"].startswith(("val_", "validation_", "test_"))
        for e in observations
    ):
        raise ValueError("Training schedules and outcomes required")
    context = selection.make_menu(link, task, public)
    values = evidence.features(context, models)
    variants = evidence.coverage(data, role)
    tags = set(evidence.all_original())
    for group in variants.values():
        tags.update(row["tag"] for row in group if row["status"] == "distinct")
    planned = {tag: evidence.test_choice(context, values, tag) for tag in sorted(tags)}
    metrics = {
        k: evaluate.forecasts(task, v["fitted"], observations)
        for k, v in models.items()
    }
    ranks = {
        arm: evidence.choose(metrics, catalog.choices(data, arm, role))
        for arm in variants
    }
    return {
        "role": role,
        "extra": bool(link["extra"]),
        "metrics": metrics,
        "tests": planned,
        "members": variants,
        "selected": ranks,
        "ordered": sorted(
            (n for n in metrics if evidence.choose(metrics, [n])),
            key=lambda n: (metrics[n]["nmse"], n),
        ),
    }


def get_training(folder: Path, prev: Path, pin: str, combo: str):
    first, method, links, old, db, laws, new = refit.load(folder, prev, pin)
    combined = composition.read(prev, combo, first["prior"], links)["train"]
    models = {
        k: {
            name: old[k][1][name]
            for name in signatures.OPERATORS
            if name != composition.FAMILY
        }
        | {composition.FAMILY: combined[k]}
        | new[k]
        for k in links
    }
    idx, public, _ = issue.packets(method, "train")
    obs = evaluate.observations(method, "train", idx, public)
    return first, method, links, old, db, laws, models, idx, public, obs


def choose_all(sources: tuple, pin: str, combo: str):
    first, method, links, _, db, _, models, idx, public, obs = sources
    rows = {
        k: route(
            db,
            db["mapping"][k],
            link,
            method["tasks"][link["case"]],
            public,
            obs[link["case"]],
            models[k],
        )
        for k, link in links.items()
    }
    return {
        "fits": pin,
        "prior": first["prior"],
        "combo": combo,
        "catalogue": first["catalogue"],
        "training": idx[ids.DIGEST],
        "roles": evidence.coverage(db),
        "rows": rows,
        "source": [
            ids.sha(Path(p.__file__))
            for p in (
                evidence,
                selection,
                robust,
                measurement,
                evaluate,
                catalog,
                composition,
            )
        ]
        + [ids.sha(Path(__file__))],
    }


def run(folder: Path, prev: Path, pin: str, combo: str):
    data = get_training(folder, prev, pin, combo)
    chosen = choose_all(data, pin, combo)
    with _lock(folder):
        return ids.write(folder / "decisions.json", chosen)[ids.DIGEST]


def verify(folder: Path, prev: Path, ref: str):
    stored = ids.read(folder / "decisions.json", ref)
    sources = get_training(folder, prev, stored["fits"], stored["combo"])
    if stored != choose_all(sources, stored["fits"], stored["combo"]) | {
        ids.DIGEST: ref
    }:
        raise ValueError("Selection changed after training")
    return stored, sources


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("fits")
    cli.add_argument("combination")
    a = cli.parse_args()
    print(run(a.folder, a.previous, a.fits, a.combination))
