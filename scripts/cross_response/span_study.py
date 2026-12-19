"""Diagnose limits of gain-only intervention repairs using training observations."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import (
    alternatives,
    matrix,
    pair_levels_score,
    parents,
    pathways,
    policy,
    rate_levels,
    response_span,
    strict,
    timing,
)


def _verified(root: Path, paths: list[Path], rates: Path):
    first, affine = pair_levels_score.verified(root, paths, root / "balanced")
    result = sealed_read(rates / "summary.json")
    plan = sealed_read(rates / "plan.json")
    expected = {
        "affine": affine["artifact_sha256"],
        "budget": policy.LIMIT,
        "guards": "original",
    }
    source = {
        "earlier": timing.implementation(),
        "stage": content_hash(Path(rate_levels.__file__).read_text()),
        "verifier": content_hash(Path(pair_levels_score.__file__).read_text()),
    }
    if (
        result["plan"] != plan["artifact_sha256"]
        or plan["config"] != expected
        or plan["code"] != source
        or set(result["cases"]) != set(affine["cases"])
    ):
        raise ValueError("Incompatible intervention studies")
    return first, affine, result


def _models(root, base, path, rates, trials, tag):
    """Reconstruct precisely the same training subset and retained fits."""
    first, affine, result = trials
    name, fold = tag.split("/")
    split = first["cases"][name][fold]
    _, rows = parents.complement(path, split)
    parent = sealed_read(base / tag / "export.json")
    decision = sealed_read(root / "study" / tag / "decision.json")
    extra = sealed_read(root / "strict" / tag / "isolated.json")
    if (
        parent["artifact_sha256"] != decision["parent"]
        or decision["artifact_sha256"] != first["decisions"][name][fold]
    ):
        raise ValueError("Unmatched training parent")
    m = parent["payload"]["choice"]["model"]
    fits = {"original": m}
    start = strict.compare(m, decision, extra)["strict"]
    if start is not None:
        fits["strict"] = start["model"]
    witness = extra["primary"]
    a = affine["cases"][tag]
    r = result["cases"][tag]
    if r["retried"] != rate_levels.needed(a):
        raise ValueError("Wrong rate branch")
    if r["retried"]:
        case = sealed_read(rates / tag / "fit.json")
        if (
            case["plan"] != result["plan"]
            or case["value"] | {"retried": True, "omitted": split["omit"]} != r
            or r["seed"] != fits["strict"]["artifact_sha256"]
        ):
            raise ValueError("Wrong rate fit")
        if r["status"] == "replayed_alternative":
            fits["preserve_levels"] = r["model"]
    elif a["status"] == "replayed_alternative":
        fits["preserve_levels"] = pair_levels_score._load_choice(
            root / "balanced" / tag / "audit.json", a, affine
        )
    if "preserve_levels" in fits:
        alternatives.verify(m, fits["preserve_levels"], rows, witness)
    return fits, rows, witness


def diagnose(model, rows, witness):
    """An unknown bound never rules out the use of any repair."""
    try:
        r = response_span.evaluate(model, rows, witness)
    except (ValueError, ArithmeticError) as e:
        return {
            "model": model["artifact_sha256"],
            "status": "unresolved",
            "reason": str(e),
        }
    if r["eligible_response"] and r["status"] == "excluded_on_stored_columns":
        raise ArithmeticError("The calculated minimum contradicts an accepted fit")
    return r


def run(root: Path, base: Path, paths: list[Path], rates: Path, out: Path):
    trials = _verified(root, paths, rates)
    lookup = {p.name: p for p in paths}
    code = {
        "base": timing.implementation(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(response_span.__file__),
                Path(matrix.__file__),
                Path(pathways.__file__),
                Path(alternatives.__file__),
            )
        },
    }
    with _lock(out):
        pin = locks.pin(out, {"trials": [x["artifact_sha256"] for x in trials]}, code)
        cases = {}
        for key in sorted(trials[-1]["cases"]):
            fits, rows, witness = _models(
                root, base, lookup[key.split("/")[0]], rates, trials, key
            )
            folder = out / key
            folder.mkdir(parents=True, exist_ok=True)
            cases[key] = {}
            for label, model in fits.items():
                row = locks.stage(
                    folder,
                    label,
                    pin,
                    lambda m=model, t=rows, p=witness: diagnose(m, t, p),
                )
                if row["model"] != model["artifact_sha256"]:
                    raise ValueError("Different model in response checkpoint")
                cases[key][label] = row
        return sealed_write(
            out / "summary.json", locks.plain({"plan": pin, "cases": cases})
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parents", "rates", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    trial = run(args.root, args.parents, args.paths, args.rates, args.out)
    print(
        Counter(
            (k, r["status"])
            for case in trial["cases"].values()
            for k, r in case.items()
        )
    )
