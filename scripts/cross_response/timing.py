"""Exploratory timing comparison on the same graph after exact preservation.

Use two additional slots on every flagged training complement. Read only
the original decisions, training observations and disjoint training-set checkpoints.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import audit, isolation, measure, parents, strict, structure, study

SLOTS = 2


def implementation():
    src = Path(__file__)
    worker = src.parent.parent / "orion_shape_refinement.py"
    return {
        "base": strict.implementation(),
        "scripts": {p.name: content_hash(p.read_text()) for p in [src, worker]},
    }


def warm_start(secondary: dict) -> dict | None:
    """Choose on the current training subset. Fallback is initialization only."""
    valid = [
        x["record"]
        for x in secondary["attempts"]
        if x["record"]
        and x["record"]["exact"]["passed"]
        and x["record"]["audit"]["protected"]
    ]
    return strict.best(valid) or min(
        valid,
        key=lambda x: (
            x["audit"]["primary"]["relative_rmse"],
            x["audit"]["nmse"],
            x["slot"],
        ),
        default=None,
    )


def _criteria(item: dict):
    p = item["audit"]["primary"]
    values = (p["relative_rmse"], p["shape"]["timing_error"])
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("Invalid contrast errors")
    return values


def prefer(new: dict, prior: dict | None) -> bool:
    """Both differences must be nonpositive up to roundoff, one strictly better."""
    if not new["audit"]["eligible"] or not new["exact"]["passed"]:
        return False
    scores = _criteria(new)
    if prior is None:
        return True
    old = _criteria(prior)
    if measure.key(new["audit"]["primary"]) != measure.key(prior["audit"]["primary"]):
        raise ValueError("Different response")
    deltas = [(n - p) / max(1.0, p) for n, p in zip(scores, old, strict=True)]
    return max(deltas) <= measure.TOL and min(deltas) < -measure.TOL


def select(prior: dict | None, attempts: list[dict]) -> dict | None:
    """Return a qualifying improvement or the earlier exact policy."""
    if prior and (not prior["audit"]["eligible"] or not prior["exact"]["passed"]):
        raise ValueError("Unqualified incumbent")
    records = (x["record"] for x in attempts if x["record"])
    return min(
        (r for r in records if prefer(r, prior)),
        key=lambda r: (*_criteria(r), r["audit"]["nmse"], r["slot"]),
        default=prior,
    )


def _attempt(model, rows, reference, primary, permitted, start, slot):
    from scripts import orion_shape_refinement

    item = strict.refit(
        model,
        rows,
        reference,
        primary,
        permitted,
        slot,
        solve=partial(orion_shape_refinement.solve, start=start),
    )
    if item["record"]:
        item["record"].update(arm="timing", id=f"timing/{slot}/local")
    return item


def refine(root: Path, pin: str, m: dict, rows: list[dict], secondary: dict):
    """Rebuild the witness and the set of allowed coefficients independently."""
    pair = secondary["primary"]
    ref, curves = audit.baseline(m, rows)
    ref["curves"] = list(curves.values())
    allowed = structure.isolated(m, rows, pair["target"])
    if pair != measure.priorities(ref)[0] or allowed != secondary["permitted"]:
        raise ValueError("Witness or permitted coordinates differ")
    warm = warm_start(secondary)
    start = warm["model"] if warm else m
    if not isolation.unchanged_except(m, start, allowed):
        raise ValueError(
            "Starting point changed the equations or a protected coefficient"
        )
    attempts = []
    if allowed:
        for slot in range(SLOTS):
            u = locks.stage(
                root,
                f"refine-{slot}",
                pin,
                lambda slot=slot: _attempt(m, rows, ref, pair, allowed, start, slot),
            )
            if u["slot"] != slot:
                raise ValueError("Wrong timing checkpoint")
            attempts.append(u)
    return start["artifact_sha256"], attempts


def _job(params):
    folder, path, key, split, root, base, method, expected = params
    _, rows = parents.complement(path, split)
    ex = parents.read(
        base, path.name, key, split, content_hash(method["base"]["base"]["frozen"])
    )
    first = sealed_read(root / "study" / path.name / key / "decision.json")
    second = sealed_read(root / "strict" / path.name / key / "isolated.json")
    if (first["artifact_sha256"], second["artifact_sha256"]) != expected or (
        ex["artifact_sha256"] != second["parent"] or first["public"] != split["public"]
    ):
        raise ValueError("Mismatched training decisions")
    parent = ex["payload"]["choice"]["model"] if second["primary"] else None
    prior = strict.compare(parent, first, second)["strict"]
    config = {
        "export": ex["artifact_sha256"],
        "first": expected[0],
        "second": expected[1],
        "public": split["public"],
        "training_only": True,
    }
    with _lock(folder):
        pin = locks.pin(folder, config, method)
        attempts = []
        warm = None
        if parent is None:
            state = "unchanged"
        elif ex["engine"] not in ("protected", "signed"):
            state = "unsupported"
        else:
            warm, attempts = refine(folder, pin, parent, rows, second)
            state = "attempted" if attempts else "no_private_coordinates"
        item = select(prior, attempts)
        if item is not prior:
            state = "improved" if prior else "new_repair"
        value = sealed_write(
            folder / "timing.json",
            config
            | {
                "plan": pin,
                "previous": prior["id"] if prior else None,
                "selected": item["id"] if item else None,
                "status": state,
                "start": warm,
                "attempts": attempts,
            },
        )
    return path.name, key, value["artifact_sha256"], state


def source(root: Path, paths: list[Path]):
    first = study.verified(root / "study", paths)
    other = strict.verified(root / "strict", paths, first)
    return (
        first,
        other,
        {
            "first": first["artifact_sha256"],
            "second": other["artifact_sha256"],
            "training_only": True,
        },
    )


def run(out: Path, root: Path, base: Path, paths: list[Path], workers: int = 1):
    first, other, config = source(root, paths)
    method = implementation()
    with _lock(out):
        plan = locks.pin(out, config, method)
        jobs = [
            (
                out / p.name / k,
                p,
                k,
                s,
                root,
                base,
                method,
                (first["decisions"][p.name][k], other["results"][p.name][k]),
            )
            for p in sorted(paths)
            for k, s in first["cases"][p.name].items()
        ]
        results = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_job, j) for j in jobs]
            for i, task in enumerate(as_completed(futures), 1):
                case, key, digest, action = task.result()
                results.setdefault(case, {})[key] = digest
                print(f"{i}/{len(jobs)} {case} {key} {action}", flush=True)
        if method != implementation():
            raise ValueError("Timing implementation changed")
        return sealed_write(
            out / "decisions.json",
            config | {"plan": plan, "method": content_hash(method), "results": results},
        )


def verified(root: Path, out: Path, paths: list[Path]):
    first, other, config = source(root, paths)
    lock = sealed_read(out / "decisions.json")
    plan = sealed_read(out / "plan.json")
    if any(lock[k] != v for k, v in config.items()) or (
        lock["method"] != content_hash(implementation())
        or lock["plan"] != plan["artifact_sha256"]
        or plan["config"] != config
        or set(lock["results"]) != set(first["cases"])
    ):
        raise ValueError("Wrong timing panel")
    for name, folds in first["cases"].items():
        if set(folds) != set(lock["results"][name]):
            raise ValueError("Incomplete timing panel")
        for key, f in folds.items():
            rec = sealed_read(out / name / key / "timing.json")
            if (
                rec["public"] != f["public"]
                or rec["artifact_sha256"] != lock["results"][name][key]
                or rec["first"] != first["decisions"][name][key]
                or rec["second"] != other["results"][name][key]
                or rec["training_only"] is not True
            ):
                raise ValueError("Changed timing receipt")
    return lock, first


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for param in ("root", "out", "parents"):
        cli.add_argument("--" + param, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", type=Path, nargs="+")
    ns = cli.parse_args()
    lock = run(ns.out, ns.root, ns.parents, ns.paths, ns.workers)
    print(lock["artifact_sha256"])
