"""Post hoc training-only controls on nominations. No fit or held-out access.

Keep the formal task, channel roles and prior training curves fixed. This
isolates the *offers* changing when inputs to construction are removed. It
does not estimate the predictive effect of the individual components.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from autoformalism.research.formal_task import Task
from scripts.feedback_paths import integrate, issue, nominate
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.hypothesis_selection import selection

from . import bounds, panel, requirements, search
from .training import Sources


def rename(brief: Brief, rows: list[dict]) -> tuple[Brief, list[dict]]:
    """Hide names, units and prose after the roles and interpretations are fixed."""
    payload = brief.task.model_dump(mode="json")
    channels = payload["channels"]
    alias = {v["name"]: f"ch_{len(channels) - i:03}" for i, v in enumerate(channels)}
    for c in channels:
        c["name"] = alias[c["name"]]
        c["unit"] = "unit"
    for m in payload["mechanisms"]:
        for key in ("source", "target"):
            m[key] = alias[m[key]]
    out = []
    for i, r in enumerate(rows):
        x = {"time": r["time"], "trajectory_id": f"train_masked_{i}"}
        for group in ("inputs", "targets", "auxiliaries", "covariates"):
            x[group] = {alias[k]: v for k, v in r[group].items()}
        out.append(x)
    return Brief("", Task.model_validate(payload)), out


def settings(brief, rows, parent, sketches):
    data = integrate.Data.prepare(brief, rows)
    ds, fixed, controls = nominate.deterministic(brief, data, parent)
    proposed, _, _ = nominate.hybrid(brief, fixed, controls, sketches)
    return ds, {k: v.model for k, v in proposed.items() if not v.start}


def compare(brief: Brief, rows: list, parent, offers: list, record: dict):
    """Hold the criteria used to audit all four nomination sets fixed."""
    claims = record["reading"]["claims"]
    needs = requirements.read(brief, claims)
    obs = bounds.observe(brief, rows, clean=True)
    ds, seeds = settings(brief, rows, parent, offers)
    other, masked = rename(brief, rows)
    descriptors, sketches = settings(other, masked, parent, offers)
    simple = [{k: c[k] for k in ("kind", "source", "target")} for c in claims]
    alt, evidence = search.nomination(
        other, descriptors, simple, sketches, masked, clean=True
    )
    raw = locks.plain({k: asdict(v) for k, v in alt.items()})
    if (
        raw != record["slots"]
        or locks.plain(evidence) != record["evidence"]
        or descriptors != ds
        or sketches != seeds
    ):
        raise ValueError("Changed nominations after masking variable identities")
    baseline = {o.model.key for o in alt.values()}
    result = {}
    for variant, reading, llm, exact in (
        ("registered", claims, seeds, True),
        ("without_additional_checks", [], seeds, True),
        ("without_sketches", claims, {}, True),
        ("without_exact_exclusions", claims, seeds, False),
    ):
        options, _ = search.nomination(brief, ds, reading, llm, rows, clean=exact)
        unique = {o.model.key: o.model for o in options.values()}
        pruned = {k for k, m in unique.items() if bounds.screen(m, obs)["excluded"]}
        witness = {k for k, m in unique.items() if not requirements.gaps(m, needs, obs)}
        if len(options) != len(alt) or len(unique) != len(baseline):
            raise ValueError("Unequal structural opportunities")
        result[variant] = {
            "structures": len(unique),
            "same_as_registered": len(baseline & unique.keys()),
            "no_missing_graph_check": len(witness),
            "training_exclusions": len(pruned),
            "both": len(witness - pruned),
            "order": list(unique),
        }
    return {"identical_after_renaming": len(alt), "modes": result}


def replay(src: Sources):
    study = src.original
    _, briefs, parents = study.load()
    historic = issue.frozen(study, selection.FITS)
    offers = ids.read(study.folder / "proposals.json", historic["offers"])["records"]
    book = ids.read(src.root / "fits/manifest.json", panel.JOINT)
    if book["plan"] != ids.content_hash(src.protocol()):
        raise ValueError("Training plan changed")
    folder = src.root / "ablation"
    tags = {"joint": panel.JOINT, "code": ids.sha(Path(__file__))}
    receipts = {}
    for key, ticket in sorted(book["tasks"].items()):
        code = key.split("/")[0]
        b = briefs[code]
        roster = ids.read(src.root / "fits" / key / "roster.json", ticket)
        item = ids.read(
            src.root / "fits" / key / "nominations.json", roster["nominations"]
        )
        _, parent, series = study.training(key, b, parents[key]["parent"])
        result = compare(b, series["rows"], parent, offers[code], item)
        saved = ids.write(folder / key / "options.json", tags | {"key": key, **result})
        receipts[key] = saved[ids.DIGEST]
        print(
            key,
            [(r["both"], r["same_as_registered"]) for r in result["modes"].values()],
        )
    return ids.write(folder / "manifest.json", tags | {"tasks": receipts})[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    print(replay(Sources.at(a.base, a.root)))
