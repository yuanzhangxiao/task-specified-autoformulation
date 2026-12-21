"""Explore a common continuous argument scale on the original simulated training fits.

This separate one-term diagnostic never participates in the registered comparison.
Fit each coefficient by linear least squares after holding the scale fixed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import isclose
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import grammar, positive, search, subset_trial, subsets
from scripts.graph_release import locks
from scripts.shape_screen.review import summary

from . import forecast, selection, transfer

GRID = np.linspace(1.0, 3.0, 9)


def term(box, choice: dict, scale: float) -> str:
    """Use only the domain of the already checked largest argument binding."""
    if not 1.0 <= scale <= 3.0:
        raise ValueError("Outside allowed scales")
    args = [box["slots"][k]["text"] for k in choice["arguments"]]
    node = grammar.compile_shape(choice["family"])
    if scale in grammar.SCALES:
        return grammar.bind(node, int(scale), *args)
    # The inner multiplier lies in [1/3,1]. Interval checks for scale
    # three continue to apply to every intermediate argument.
    return grammar.bind(node, 3, *(f"({scale / 3!r}*({v}))" for v in args))


def solve(box, texts):
    """One independent regression per candidate term, sharing affine columns."""
    case = box["case"]
    inputs = tuple(case["contract"]["external_inputs"])
    matrix, observed = subsets.design(
        case["rows"], case["target"], inputs, texts, positive.RATE, box["scale"]
    )
    n = len(inputs) + 1
    result = {}
    for j, t in enumerate(("", *texts)):
        x = matrix[:, :n] if not t else matrix[:, [*range(n), n + j - 1]]
        est = np.linalg.lstsq(x, observed, rcond=subsets.RCOND)[0]
        err = observed - x @ est
        result[t] = (float(err @ err), est.tolist())
    return result


def profile(box: dict, menus: dict[str, list[str]]) -> dict:
    """Search the same one-term class with and without intermediate scales."""
    families = sorted({s for forms in menus.values() for s in forms})
    bindings = search.menu(box["slots"], tuple(families))
    keys = {
        k: set(search.menu(box["slots"], tuple(v))) | {""} for k, v in menus.items()
    }
    values = solve(box, tuple(bindings))
    choices = bindings | {"": None}
    fixed = {k: set(v) for k, v in keys.items()}
    for entry, form in bindings.items():
        if form["scale"] != 3:
            continue
        related = [k for k, v in fixed.items() if entry in v]

        def evaluate(s, choice=form, pools=related):
            num = float(s)
            text = term(box, choice, num)
            if text not in values:
                values[text] = solve(box, (text,))[text]
            choices.setdefault(text, choice | {"scale": num})
            for pool in pools:
                keys[pool].add(text)
            return values[text][0]

        scan = list(map(evaluate, GRID))
        loc = int(np.argmin(scan))
        bounds = (GRID[max(0, loc - 1)], GRID[min(len(GRID) - 1, loc + 1)])
        minimize_scalar(
            evaluate,
            method="bounded",
            bounds=bounds,
            options={"xatol": 1e-9, "maxiter": 40},
        )

    case = box["case"]

    def winner(candidates):
        best = min(values[k][0] for k in candidates)
        chosen = min(
            (k for k in candidates if values[k][0] <= best + 1e-14),
            key=lambda k: (len(k), k),
        )
        loss, coefs = values[chosen]
        model = subset_trial._model(
            case,
            list(case["spec"]["formula"]["parameters"]),
            [chosen] if chosen else [],
            coefs,
        )
        check = positive.score(model, case["rows"], box["scale"])
        if not isclose(check, loss, rel_tol=1e-7, abs_tol=1e-11):
            raise ValueError("Fitting mismatch")
        return {
            "training": check,
            "term": choices[chosen],
            "model": model,
            "count": len(candidates),
        }

    return {k: {"grid": winner(fixed[k]), "fitted": winner(v)} for k, v in keys.items()}


def _one(job):
    root, i, pin, proposals = job
    box = transfer.training(i)
    for r in proposals:
        if content_hash(box) != r["training"]:
            raise ValueError("Unmatched simulation")
    menus = {
        f"{a}-{j}": v[a]["forms"]
        for j, v in enumerate(proposals)
        for a in ("catalog", "surface")
    }
    menus["wide"] = list(search.families("wide", 0))
    tag = f"law-{i:02d}"
    locks.stage(root, tag, pin, partial(profile, box, menus))
    print(tag, flush=True)
    return tag, sealed_read(root / (tag + ".json"))["artifact_sha256"]


def run(root: Path, workers: int = 3):
    code = {
        "fit": selection.identity(),
        "driver": content_hash(Path(__file__).read_text()),
        "forecast": content_hash(Path(forecast.__file__).read_text()),
    }
    data, _ = summary(root, "selection")
    batch = selection.batches(root)
    if sealed_read(root / "selection" / "plan.json")["config"][
        "batches"
    ] != locks.plain(batch):
        raise ValueError("Different sampled proposals")
    path = root / "scales"
    with _lock(path):
        pin = locks.pin(path, {"selection": data["artifact_sha256"]}, code)
        items = [
            (path, i, pin, [batch[j]["subjects"][i] for j in range(len(batch))])
            for i in range(transfer.N)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fits = dict(pool.map(_one, items))
        complete = sealed_write(path / "summary.json", {"plan": pin, "cases": fits})
        choices = []
        for i in range(transfer.N):
            tag = f"law-{i:02d}"
            choice = sealed_read(path / (tag + ".json"))
            if choice["plan"] != pin or choice["artifact_sha256"] != fits[tag]:
                raise ValueError("Unmatched diagnostic choice")
            choices.append(choice["value"])
    result = root / "scale-replay"
    with _lock(result):
        pin = locks.pin(result, {"fit": complete["artifact_sha256"]}, code)
        for i, menu in enumerate(choices):
            fresh, _ = transfer.simulate(i, transfer.FRESH, forecast.EVENTS)
            scale = transfer.training(i)["scale"]
            for alternatives in menu.values():
                for record in alternatives.values():
                    record["fresh"] = positive.score(record.pop("model"), fresh, scale)
        return sealed_write(result / "summary.json", {"plan": pin, "rows": choices})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=3)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
