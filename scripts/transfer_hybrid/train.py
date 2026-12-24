"""Seal a paired fit for every output. No evaluator or simulator is imported."""

from __future__ import annotations

import argparse
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

from scripts.formal_evaluation import identity as ids
from scripts.graph_release import search, topology
from scripts.graph_release.release import read_json
from scripts.open_expansion import formula

from . import campaign, fit, profile, screen
from . import records as r

PLAN_FIELDS = ("driver", "mode", "sign", "doubling")
POLICIES = ("D", *(f"{a}{s}" for s in r.SEEDS for a in r.ARMS[1:]))
PARAMS = {
    "depth": fit.DEPTH,
    "width": screen.WIDTH,
    "protected": screen.PROTECTED,
    "limit": profile.LIMIT,
    "absolute": fit.ABS,
    "relative": fit.REL,
}


def name(arm: str, seed: int) -> str:
    return "D" if arm == "D" else f"{arm}{seed}"


def environment():
    """Record all numerical search sources separately from the scorer."""
    return {
        "local": r.sources(
            "operators", "modes", "signals", "screen", "profile", "fit", "train"
        ),
        "shared": {
            m.__name__: ids.sha(Path(m.__file__)) for m in (search, topology, formula)
        },
        "platform": [
            platform.python_version(),
            platform.machine(),
            np.__version__,
            scipy.__version__,
        ],
        "budget": PARAMS,
    }


def verified_proposals(root: Path, design: str, first: str, second: str):
    """Rederive the payloads and check every receipt against its issued request."""
    states = ids.read(root / "states.json", first)
    forms = ids.read(root / "forms.json", second)
    if (
        campaign.audit(root, design, None, states["plan"]) != first
        or campaign.audit(root, design, first, forms["plan"]) != second
    ):
        raise ValueError("Unverified language-model replies")
    return states["rows"], forms["rows"]


def policies(key: str, states: dict, forms: dict) -> dict:
    """Strip names, paths, arbitrary explanations and random seeds before fitting."""
    result = {"D": fit.EMPTY}
    for seed in r.SEEDS:
        row = f"{key}-{seed}"
        facts = [{f: h[f] for f in PLAN_FIELDS} for h in states[row]["states"]]
        result[name("L", seed)] = fit.Proposal(facts, {})
        result[name("LF", seed)] = fit.Proposal(facts, forms[row]["groups"])
    return result


def paired(data: r.Training, proposals: dict) -> dict:
    """Charge profiles per invitation even when reusing the exact same solve."""
    if tuple(proposals) != POLICIES or proposals["D"] != fit.EMPTY:
        raise ValueError("Unmatched trial")
    for seed in r.SEEDS:
        a, b = [proposals[name(arm, seed)] for arm in r.ARMS[1:]]
        if a.states != b.states or a.groups:
            raise ValueError("Different hypotheses across hybrids")
    solver = fit.Engine(data)
    primary = {k: solver.search(v) for k, v in proposals.items()}
    common = min(row["arms_cost"]["calls"] for row in primary.values())
    exact = {}
    for k, x in primary.items():
        # This sensitivity uses only prefixes of the charged primary profiles.
        replay = (
            x
            if x["arms_cost"]["calls"] == common
            else solver.search(proposals[k], limit=common)
        )
        exact[k] = {
            field: val
            for field, val in replay.items()
            if field not in ("fits", "operators", "null")
        }
        if replay["arms_cost"]["calls"] != common:
            raise ValueError("Different trial prefix length")
    return {"primary": primary, "prefix": exact, "common": common}


def validate(row: dict, context: dict) -> None:
    if row["context"] != context:
        raise ValueError("Changed study, case or solver")
    for key in ("primary", "prefix"):
        ids.exact(row[key], set(POLICIES))
        for name_, out in row[key].items():
            budget = out["arms_cost"]
            if not (
                0 <= budget["slots"] <= fit.DEPTH * screen.WIDTH
                and budget["slots"]
                <= budget["calls"]
                <= profile.LIMIT * budget["slots"]
            ):
                raise ValueError("Over budget")
            if key == "prefix":
                if budget["calls"] != row["common"]:
                    raise ValueError("Different trial budget")
                continue
            logs = out["fits"]
            if (
                len(logs) != budget["slots"]
                or sum(q["calls"] for q in logs) != budget["calls"]
                or any(not 1 <= q["calls"] <= profile.LIMIT for q in logs)
                or any(
                    q["sponsor"] and (q["slot"] - 1) % screen.WIDTH < screen.PROTECTED
                    for q in logs
                )
                or (
                    not name_.startswith("LF")
                    and (out["operators"] or budget["extra_screen"])
                )
                or (name_ == "D" and any(q["sponsor"] for q in logs))
            ):
                raise ValueError("Wrong candidate allocation")


def _one(args):
    root, key, spec, study, proposals, redo = args
    loc = root / "decisions" / (key + ".json")
    data = r.training(root, key, spec)
    context = {"case": key, "training": spec["training"], "study": study}
    if loc.exists() and not redo:
        row = ids.read(loc, read_json(loc)[ids.DIGEST])
    else:
        row = ids.write(loc, {"context": context} | paired(data, proposals))
    validate(row, context)
    return key, row[ids.DIGEST]


def settings(design: str, first: str, second: str):
    return {"design": design, "states": first, "forms": second, "engine": environment()}


def run(
    root: Path, design: str, first: str, second: str, workers: int = 1, *, redo=False
):
    if not 1 <= workers <= 12:
        raise ValueError("Worker count")
    packet = r.release(root, design)
    states, forms = verified_proposals(root, design, first, second)
    meta = settings(design, first, second)
    study = ids.content_hash(meta)
    jobs = [
        (root, k, v, study, policies(k, states, forms), redo)
        for k, v in sorted(packet["cases"].items())
    ]
    if workers == 1:
        done = dict(map(_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done = dict(pool.map(_one, jobs))
    return ids.write(root / "decisions.json", meta | {"results": done})[ids.DIGEST]


def open_run(root, design, pin):
    packet = r.release(root, design)
    history = ids.read(root / "decisions.json", pin)
    meta = settings(design, history["states"], history["forms"])
    if history != meta | {"results": history["results"], ids.DIGEST: pin}:
        raise ValueError("Different training conditions")
    ids.exact(history["results"], set(packet["cases"]))
    for k, key in history["results"].items():
        info = {
            "case": k,
            "training": packet["cases"][k]["training"],
            "study": ids.content_hash(meta),
        }
        validate(ids.read(root / "decisions" / (k + ".json"), key), info)
    return packet, history


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for x in ("design", "states", "forms"):
        p.add_argument(x)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--redo", action="store_true", help="Recompute and require identical results"
    )
    args = p.parse_args()
    print(
        run(
            args.root,
            args.design,
            args.states,
            args.forms,
            args.workers,
            redo=args.redo,
        )
    )
