"""Separate effects of additive vocabulary and search on scheduled simulations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from math import comb, isclose, isfinite
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import positive, replicate, search, subsets

METHODS = ("greedy", "exhaustive")
CHECKS = (
    ("proposed", "small"),
    ("proposed", "three_shapes"),
    ("proposed", "arity"),
    ("combined", "wide"),
    ("wide", "known"),
)
OFFSET = 10000
SCHEDULES = 24


def _menus(box: dict, forms: list[str]) -> tuple[tuple[str, ...], dict]:
    """Use the original seven menus, preserving failure if no idea was usable."""
    slots = {
        name: box["slots"][name]
        for name in box["case"]["contract"]["external_inputs"]
        if name in box["slots"]
    }
    menus = {}
    fixed = replicate.policies(None)
    for key, (mode, extra) in (fixed | replicate.policies(forms)).items():
        shapes = search.families(mode, 0, tuple(extra))
        menus[key] = search.menu(slots, shapes) if forms or key in fixed else {}
    expressions = tuple(sorted({expr for m in menus.values() for expr in m}))
    return expressions, menus


def _model(
    case: dict, mandatory: list[str], terms: list[str], theta: list[float]
) -> dict:
    """Materialize the fitted restricted scalar model for independent replay."""
    spec = deepcopy(case["spec"])
    keys = mandatory.copy()
    for term in terms:
        spec, gain = search.append(spec, case["target"], term)
        keys.append(gain)
    if set(keys) != set(spec["formula"]["parameters"]):
        raise ValueError("Unexpected free coefficients in the control")
    spec["formula"]["parameters"] = dict(zip(keys, theta, strict=True))
    return spec


def choose(box: dict, scale: float, forms: list[str]) -> dict:
    """Use training only. No system identifier or new schedule enters the search."""
    expressions, menus = _menus(box, forms)
    case = box["case"]
    names = tuple(case["contract"]["external_inputs"])
    fixed = 1 + len(names)
    mandatory = list(case["spec"]["formula"]["parameters"])
    if len(mandatory) != fixed:
        raise ValueError("Expected an affine parent with fixed decay")
    a, b = subsets.design(
        case["rows"], case["target"], names, expressions, positive.RATE, scale
    )
    ids = {
        arm: tuple(i for i, term in enumerate(expressions) if term in menu)
        for arm, menu in menus.items()
    }
    losses = subsets.losses(a, b, fixed, ids)
    selected, cache = {}, {}
    for arm, allowed in ids.items():
        entry = {
            "bindings": len(allowed),
            "supports": sum(comb(len(allowed), k) for k in range(subsets.LIMIT + 1)),
        }
        for method, path in subsets.select(losses, allowed).items():
            chosen = path[-1]
            terms = [expressions[i] for i in chosen]
            if chosen not in cache:
                p = subsets.coefficients(a, b, fixed, chosen, losses[chosen])
                model = _model(case, mandatory, terms, p)
                replay = positive.score(model, case["rows"], scale)
                if not isclose(
                    replay, losses[chosen], rel_tol=1e-8, abs_tol=subsets.TIE
                ):
                    raise ArithmeticError("Training rollout disagrees with projection")
                cache[chosen] = model
            entry[method] = {
                "training": [losses[x] for x in path],
                "terms": [menus[arm][term] for term in terms],
                "model": cache[chosen],
            }
        selected[arm] = entry
    return {"distinct_supports": len(losses), "arms": selected}


def _identity() -> dict:
    return {
        "previous": replicate._identity(),
        "search": content_hash(Path(subsets.__file__).read_text()),
        "trial": content_hash(Path(__file__).read_text()),
    }


def _setup(source: Path, original: Path) -> tuple[dict, dict]:
    a, fixed = replicate._read(original, source, False)
    b, proposals = replicate._read(original, source, True)
    ideas = replicate._ideas(source)
    if set(fixed) != set(proposals):
        raise ValueError("Mismatched training runs")
    specs = {}
    for tag, row in fixed.items():
        fields = ("name", "seed", "training", "parent", "scale")
        if any(row[k] != proposals[tag][k] for k in fields):
            raise ValueError("Different training cases")
        specs[tag] = {
            **{k: row[k] for k in fields if k != "parent"},
            "forms": ideas[row["name"]]["forms"],
        }
    config = {
        "inputs": [a, b],
        "protocol": content_hash(
            (Path(__file__).parents[2] / "docs/PHASE_C_FAMILY_SUBSETS.md")
            .read_text()
            .split("<!-- results -->")[0]
            .rstrip()
        ),
        "cases": specs,
        "schedule_offset": OFFSET,
        "schedules": SCHEDULES,
    }
    return config, _identity()


def _fit(job) -> tuple[str, str]:
    folder, pin, tag, entry = job
    key = content_hash([pin, tag, entry])

    def train():
        box = replicate.training(entry["name"], entry["seed"])
        if content_hash(box) != entry["training"]:
            raise ValueError("Training rows changed")
        return choose(box, entry["scale"], entry["forms"])

    result = locks.stage(folder, tag, key, train)
    print(tag, result["distinct_supports"], flush=True)
    return tag, content_hash(result)


def freeze(root: Path, source: Path, original: Path, workers: int = 1) -> dict:
    """Pin the receipts and complete every training choice before scoring."""
    config, code = _setup(source, original)
    folder = root / "fits"
    with _lock(folder):
        pin = locks.pin(folder, config, code)
        jobs = [(folder, pin, t, entry) for t, entry in config["cases"].items()]
        with ProcessPoolExecutor(max_workers=workers) as group:
            records = dict(group.map(_fit, jobs))
        if (config, code) != _setup(source, original):
            raise ValueError("Inputs changed during the comparison")
        return sealed_write(folder / "freeze.json", {"plan": pin, "records": records})


def _verify(root: Path, source: Path, original: Path):
    folder = root / "fits"
    saved = sealed_read(folder / "freeze.json")
    plan = sealed_read(folder / "plan.json")
    config, code = _setup(source, original)
    if (
        saved["plan"] != plan["artifact_sha256"]
        or not plan["training_only"]
        or plan["config"] != config
        or plan["code"] != code
        or set(config["cases"]) != set(saved["records"])
    ):
        raise ValueError("Incomplete or different fit plan")
    models = {}
    for tag, entry in config["cases"].items():
        fit = sealed_read(folder / f"{tag}.json")
        if (
            fit["plan"] != content_hash([saved["plan"], tag, entry])
            or content_hash(fit["value"]) != saved["records"][tag]
        ):
            raise ValueError("Changed selection")
        models[tag] = (entry, fit["value"])
    return saved["artifact_sha256"], models


def _fresh(entry: dict, fit: dict) -> dict:
    """Use post-start targets only to measure rollout error after fitting."""
    fresh, _ = positive.simulate(entry["name"], entry["seed"] + OFFSET, SCHEDULES)
    scores, cache = {}, {}
    for arm, data in fit["arms"].items():
        scores[arm] = {}
        for method in METHODS:
            item = data[method]
            key = content_hash(item["model"])
            if key not in cache:
                error = positive.score(item["model"], fresh, entry["scale"])
                if not isfinite(error) or error < 0:
                    raise ValueError("Bad forecast")
                cache[key] = error
            scores[arm][method] = {
                "training": item["training"],
                "terms": item["terms"],
                "fresh": cache[key],
            }
    return {
        "system": entry["name"],
        "seed": entry["seed"],
        "schedule": content_hash(fresh),
        "arms": scores,
        "distinct_supports": fit["distinct_supports"],
    }


def summarize(rows: list[dict]) -> dict:
    """Pair all seven searches on the same schedule draws for one mechanism."""
    if (
        not rows
        or len({r["seed"] for r in rows}) != len(rows)
        or len({r["system"] for r in rows}) != 1
    ):
        raise ValueError("Expected distinct schedule draws on one system")
    means = {}
    for arm in rows[0]["arms"]:
        for method in METHODS:
            choices = [r["arms"][arm][method] for r in rows]
            means[f"{arm}-{method}"] = {
                "training": [
                    fmean(x["training"][i] for x in choices)
                    for i in range(subsets.LIMIT)
                ],
                "fresh": fmean(x["fresh"] for x in choices),
            }

    def compare(left, right):
        out = {}
        for score in ("training", "fresh"):
            delta = []
            for row in rows:
                one, two = (
                    row["arms"][arm][method][score] for arm, method in (left, right)
                )
                delta.append(one[-1] - two[-1] if score == "training" else one - two)
            out[score] = {
                "lower": sum(d < -replicate.EPS for d in delta),
                "tied": sum(abs(d) <= replicate.EPS for d in delta),
                "higher": sum(d > replicate.EPS for d in delta),
                "delta": fmean(delta),
            }
        return out

    return {
        "means": means,
        "exhaustive_vs_greedy": {
            k: compare((k, "exhaustive"), (k, "greedy")) for k in rows[0]["arms"]
        },
        "exhaustive_menus": {
            f"{a}-{b}": compare((a, "exhaustive"), (b, "exhaustive")) for a, b in CHECKS
        },
    }


def score(root: Path, source: Path, original: Path, workers: int = 1) -> dict:
    del workers
    freeze_id, models = _verify(root, source, original)
    folder = root / "scores"
    with _lock(folder):
        pin = locks.pin(folder, {"fits": freeze_id}, _identity())
        rows = {
            t: locks.stage(folder, t, content_hash([pin, t]), partial(_fresh, *data))
            for t, data in models.items()
        }
        cases = {
            name: summarize([r for r in rows.values() if r["system"] == name])
            for name in positive.TRUTHS
        }
        return sealed_write(
            folder / "summary.json", {"plan": pin, "draws": rows, "cases": cases}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score"))
    for key in ("root", "source", "original"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int)
    args = vars(parser.parse_args())
    action = args.pop("action")
    print((score if action == "score" else freeze)(**args)["artifact_sha256"])
