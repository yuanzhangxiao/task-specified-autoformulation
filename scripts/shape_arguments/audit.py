"""Trace every new term to a pre-fit menu and reconstruct each forecast."""

from __future__ import annotations

import argparse
import base64
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.open_expansion import formula, profile, report, search

from . import assessment, metrics, operations, panel, policies, screen


def check_law(item: dict) -> None:
    """Compare the published mathematical formula against independent generation."""
    law = panel.Law(**item["law"])
    u, v = np.random.default_rng(240183).uniform(-1, 1, (2, 4096))
    x, y = np.tanh(u), np.tanh(v)
    term = formula.compile_form(item["expression"])
    np.testing.assert_allclose(
        term.values(x, y, item["parameters"]), law.raw(x, y), atol=1e-13, rtol=1e-13
    )


def check_terms(model: dict, offers: list[dict], pair: tuple) -> None:
    """Reject a new operation, argument or input order introduced after ranking."""
    prior = list(search.wide(pair))
    whitelist = set()
    if len(offers) != search.WIDTH or len(model["terms"]) > 3:
        raise ValueError("Budget mismatch")
    for slot in offers:
        arg, op = slot["template"], slot["proposal"]
        if arg is None and slot["family"] is None:
            continue
        if arg not in screen.TEMPLATES or operations.bind(op, arg) != slot["family"]:
            raise ValueError("Proposed operation or nominated argument changed")
        whitelist.add(slot["family"])
    for term in model["terms"]:
        if term in prior:
            continue
        if (
            term["source"] != "expansion"
            or term["family"] not in whitelist
            or term["arguments"] != list(pair)
            or term["evaluations"] > profile.BUDGET
        ):
            raise ValueError("Winner outside offer set")


def compare_menus(menus: dict, forms: list[str], ranked: dict) -> None:
    """The three 20B variants must share the exact same operation requests."""
    ordered = policies.as_three(forms) * 2
    for name in ("lm_shape", "lm_fixed", "lm_random"):
        if [q["proposal"] for q in menus[name]] != ordered:
            raise ValueError("Operation assignment changed across argument arms")
    for prefix in ("lm", "preset"):
        fixed = menus[prefix + "_fixed"]
        chosen = menus[prefix + "_shape"]
        for i in range(3):
            op = fixed[i]["proposal"]
            table = ranked[op]["ranking"]
            scores = [v["template"] for v in table if v["score"] is not None]
            if len(scores) >= 2 and scores[:2] != [
                chosen[i]["template"],
                chosen[i + 3]["template"],
            ]:
                raise ValueError("Did not use the two pre-fit nominees")
            actual = [fixed[i]["template"], fixed[i + 3]["template"]]
            if set(screen.FIXED) <= {v["template"] for v in table} and actual != list(
                screen.FIXED
            ):
                raise ValueError("Unexpected fixed pair")


def case_data(entry: dict) -> dict:
    """Attach cached scores, models and slot ledgers, including failures."""
    ev = entry["evaluation"]
    plan = entry["plan"]["assignment"]
    law = panel.Law(**ev["law"])
    draws = {}
    for j, reply in entry["draws"].items():
        menus = plan["draws"][j]
        compare_menus(menus, reply["forms"], plan["rankings"])
        models = assessment.candidates(entry, j) | ev["reference"]["models"]
        for m, slots in menus.items():
            check_terms(models[m], slots, tuple(plan["pair"]))
        draws[j] = {
            "seed": reply["seed"],
            "status": reply["status"],
            "operations": reply["forms"],
            "models": models,
            "scores": ev["draws"][j]["scores"],
            "named": ev["draws"][j]["named"],
            "slots": menus,
            "costs": {m: metrics.cost(entry, j, m) for m in menus},
        }
    data = {
        "law": ev["law"],
        "expression": law.form(),
        "parameters": law.parameters(),
        "reference": ev["reference"]["screen"],
        "pair": plan["pair"],
        "scale": ev["scale"],
        "draws": draws,
        "donors": entry["plan"]["donors"],
    }
    check_law(data)
    return data


def curves(item: dict, box: dict, i: int) -> dict:
    """Cache replayed trajectories once per law, retaining full precision."""
    plotted, raw = report._trace(item, box, panel.simulate(i, forecast=True))
    stream = io.BytesIO()
    np.savez_compressed(stream, **raw)
    return {
        "links": plotted["links"],
        "arrays": base64.b64encode(stream.getvalue()).decode("ascii"),
    }


def _worker(task: tuple) -> tuple[str, str]:
    folder, pin, i, key, record = task

    def make():
        return curves(case_data(record), record["box"], i)

    result = locks.stage(folder, key, content_hash([pin, key]), make)
    return key, content_hash(result)


def setup(root: Path) -> tuple[dict, dict, str]:
    index, rows = assessment.load(root)
    metrics_saved = sealed_read(root / "scores.json")
    if metrics_saved["plan"] != index["artifact_sha256"] or content_hash(
        metrics.summarize(rows)
    ) != content_hash(metrics_saved["value"]):
        raise ValueError("Mismatched aggregate")
    digest = content_hash(
        [
            metrics_saved["artifact_sha256"],
            *[
                Path(p).read_text()
                for p in (__file__, report.__file__, metrics.__file__)
            ],
        ]
    )
    return metrics_saved["value"], rows, digest


def replay(root: Path, workers: int) -> dict:
    """Perform deterministic per-case replay after sealed selections."""
    _, rows, pin = setup(root)
    dest = root / "replay"
    with _lock(dest):
        tasks = [(dest, pin, i, k, r) for i, (k, r) in enumerate(rows.items())]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            items = dict(pool.map(_worker, tasks))
        return sealed_write(dest / "index.json", {"plan": pin, "items": items})


def read_case(folder: Path, index: dict, name: str) -> tuple[dict, dict]:
    rec = sealed_read(folder / f"{name}.json")
    if (
        rec["plan"] != content_hash([index["plan"], name])
        or content_hash(rec["value"]) != index["items"][name]
    ):
        raise ValueError("Unmatched curve identity")
    data = rec["value"]
    with np.load(
        io.BytesIO(base64.b64decode(data["arrays"], validate=True)), allow_pickle=False
    ) as arrays:
        raw = dict(arrays)
    return data["links"], raw


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(replay(args.root, args.workers)["artifact_sha256"])
