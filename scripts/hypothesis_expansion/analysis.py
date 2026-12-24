"""Descriptor-level, pair-level and graph-level outcomes with distinct units."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.latent_predictions import signatures

from . import catalog, certificate, competition, evidence, score


def profile(rows: list) -> dict:
    """Do not infer a data match from a compatible equation."""
    return {
        "pairs": len(rows),
        "slots": sum(bool(v[k]) for v in rows for k in "AB"),
        "either": sum(bool(v["A"] or v["B"]) for v in rows),
        "both": sum(bool(v["A"] and v["B"]) for v in rows),
        "distinct": sum(v["status"] == "distinct" for v in rows),
        "overlap": sum(v["status"] == "overlap" for v in rows),
        "unique_roles": len({(v["role"], v["tag"]) for v in rows if "tag" in v}),
    }


def scope(db: dict) -> dict:
    """Compute the exact feasibility envelope for the original cohort."""
    complete = {
        str(certificate.pattern(pred)): pred
        for _, _, _, pred in certificate.menu()
        if pred["doubling"] is not None
    }
    ceiling = [
        evidence.classify(r["pair"], complete) | {"role": r["role"]}
        for r in evidence.originals(db)
    ]
    unserved = [s for s in db["slots"] if not s["old"]]
    reasons = Counter(s["restriction"] or "feasible" for s in unserved)
    return {
        "patterns": len(complete),
        "unserved": len(unserved),
        "unique_requests": len({s["calls"]["direct"] for s in unserved}),
        "reasons": dict(reasons),
        "library_all_signatures": profile(ceiling),
    }


def shape_flags(db: dict) -> dict:
    """Count genuinely different mathematics independently of coefficient units."""
    old = {
        certificate.compile_family(spec).shape()
        for spec in certificate.original().values()
    }
    menu = {f.shape() for _, _, f, _ in certificate.menu()}
    control = {
        certificate.compile_family(db["library"][k]).shape()
        for k in catalog.choices(db, catalog.AUTO)
    }
    results = {}
    for k, spec in db["library"].items():
        f = certificate.compile_family(spec)
        signature = f.shape()
        results[k] = {
            "in_old": signature in old,
            "in_control": signature in control,
            "in_menu": signature in menu,
            "instantaneous": not f.direct.zero,
            "no_relaxation_at_zero": not f.speed.num[0],
            "prediction": certificate.prediction(f),
        }
    return results


def offer_stats(db: dict) -> dict:
    """One direct nomination per slot per mode. Union costs both requests."""
    flags = shape_flags(db)
    missing = [v for v in db["slots"] if not v["old"]]
    result = {}
    for arm in next(iter(db["roles"].values())):
        if arm in (catalog.BASE, catalog.ALL):
            continue
        modes = competition.MODES if arm == catalog.BOTH else (arm,)
        values = [[v["offers"][i] for i in modes] for v in missing]

        def total(field, rows=values):
            return sum(any(o.get(field) for o in pair) for pair in rows)

        accepted = {o["id"] for row in values for o in row if o.get("id")}
        novel = {n for n in accepted if not flags[n]["in_menu"]}
        target_rows = [
            v
            for v, row in zip(missing, values, strict=True)
            if any(p.get("id") for p in row)
        ]
        if any(v["restriction"] for v in target_rows):
            raise ArithmeticError("Certified offer contradicts feasibility")
        result[arm] = {
            "status": dict(Counter(p["status"] for row in values for p in row)),
            "per_slot": total("id"),
            "single_size": total("unit"),
            "grid": total("grid"),
            "right_slope": total("slope_after"),
            "patterns": len({certificate.pattern(r["claim"]) for r in target_rows}),
            "new": sorted(accepted),
            "beyond_menu": sorted(novel),
            "unique_requests_served": len({s["calls"]["direct"] for s in target_rows}),
            "beyond_menu_shapes": len(
                {certificate.compile_family(db["library"][k]).shape() for k in novel}
            ),
        }
    return result


def graph_profile(db: dict, decisions: dict, results: dict, arm: str, extra: bool):
    """A graph is never promoted due to its validation performance."""
    panels = {k: panel for k, panel in results.items() if panel["extra"] == extra}
    tags = set()
    fitted = []
    for k, panel in panels.items():
        dec = decisions[k]
        tags.update(
            (k, row["tag"])
            for row in dec["members"][arm]
            if row["status"] == "distinct"
        )
        for n in catalog.choices(db, arm, dec["role"]):
            if n not in signatures.OPERATORS:
                fitted.append(panel["metrics"]["train"][n])
    changes = {
        k: p["selected"][arm]
        for k, p in panels.items()
        if p["selected"][arm] != p["selected"][catalog.BASE]
    }
    splits = {}
    for split in ("train", "val"):
        measures = [panels[k]["tests"][t][split] for k, t in sorted(tags)]
        losses = [v["comparisons"][split][arm] for v in panels.values()]
        valid = [v for v in losses if "value" in v]
        splits[split] = {
            "counts": dict(Counter(r["issue"] or r["match"] for r in measures)),
            "exclusive": sum(r.get("match") in ("left", "right") for r in measures),
            "scored": len(valid),
            "mean": fmean(v["value"] for v in valid) if valid else None,
            "base": fmean(v["base"] for v in valid) if valid else None,
            "compared": dict(Counter(v.get("practical", v["status"]) for v in losses)),
        }
    return {
        "graphs": len(panels),
        "extra_fits": len(fitted),
        "finite": sum(v["nmse"] is not None for v in fitted),
        "admitted": sum(v["nmse"] is not None and not v["warnings"] for v in fitted),
        "changes": changes,
        "comparisons": len(tags),
        **splits,
    }


def characterize(data: dict, decisions: dict, results: dict):
    cover = evidence.coverage(data)
    if (
        decisions["roles"] != cover
        or decisions["rows"].keys() != results["rows"].keys()
    ):
        raise ValueError("Unmatched results")
    return {
        "scope": scope(data),
        "offers": offer_stats(data),
        "traits": shape_flags(data),
        "pairs": {arm: profile(values) for arm, values in cover.items()},
        "panels": {
            group: {
                arm: graph_profile(data, decisions["rows"], results["rows"], arm, extra)
                for arm in cover
            }
            for group, extra in (("frozen", False), ("additional", True))
        },
    }


def transfer(data: dict, trials: list) -> dict:
    """Reuse every accepted equation across the same roles with entirely new seeds."""
    new = [r for r in trials if not r["prior"]]
    results = {}
    for condition in (*competition.CONDITIONS, "all"):
        rows = [r for r in new if condition == "all" or r["arm"] == condition]
        results[condition] = {
            k: profile(v) for k, v in evidence.coverage(data, samples=rows).items()
        }
    return results


def read(folder: Path, pin: str):
    report = ids.read(folder / "scores.json", pin)
    if report["source"] != ids.sha(Path(score.__file__)):
        raise ValueError("Scoring changed")
    decisions = ids.read(folder / "decisions.json", report["decisions"])
    db = catalog.read(folder, decisions["catalogue"])
    return db, decisions, report


def run(folder: Path, pin: str, match: str | None):
    db, dec, report = read(folder, pin)
    values = characterize(db, dec, report)
    if match:
        pairs = ids.read(folder.parent / "matched.json", match)
        cases = ids.read(folder.parent / "comparison.json", pairs["responses"])
        plan = ids.read(folder.parent / "comparison_plan.json", cases["plan"])
        if db["mapping"] != plan["mapping"]:
            raise ValueError("Transfer to a different setup was not registered")
        values["transfer"] = transfer(db, pairs["rows"])
    name = "assessment" if match else "pilot"
    with _lock(folder):
        return ids.write(
            folder / (name + ".json"),
            values
            | {
                "results": pin,
                "matched": match,
                "source": ids.sha(Path(__file__)),
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("results")
    cli.add_argument("--matched")
    a = cli.parse_args()
    print(run(a.folder, a.results, a.matched))
