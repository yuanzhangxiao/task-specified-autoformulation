"""Compare changes to existing dependencies against additions requiring new edges."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import edits, optimize, ranking, search, train

SOURCES = (("m",), ("u", "m"), ("x",), ("v",))
EQUATIONS = (("m",), ("x", "v"), ("x",), ("v",), ("y",))
BASE = {"m": "mu", "x": "muxv", "v": "muxv", "y": "mxvy"}
ARMS = ("fixed", "edges")


def added(term: str) -> tuple[tuple[str, str], ...]:
    """Compute newly permitted direct dependencies from a term's support."""
    edits.validate((term,))
    index, factors = edits.MENU[term]
    rhs = {s for i in factors for s in SOURCES[i]}
    return tuple(sorted((s, j) for j in EQUATIONS[index] for s in rhs - set(BASE[j])))


def menu(arm: str) -> tuple[str, ...]:
    if arm not in ARMS:
        raise ValueError("Unknown graph restriction")
    return tuple(k for k in edits.MENU if bool(added(k)) == (arm == "edges"))


def identity() -> dict:
    return {"source": content_hash(Path(__file__).read_text()), "fit": train.identity()}


def run(
    folder: Path, key: str, arm: str, rows: list[dict], path: Path, token: str
) -> dict:
    """Hold the parent, solver, optimizer, mesh and cost caps fixed."""
    parent = sealed_read(path / "parent.json")
    if parent["artifact_sha256"] != token:
        raise ValueError("Wrong training subset")
    base = parent["parent"]["model"]
    data, pinned, p = optimize.basis(rows, base)
    panel = optimize.Panel(data)
    allowed = menu(arm)
    support = ()
    blocked = set()
    log = []
    trials = []
    initial = locks.stage(folder, "initial", key, partial(panel.audit, support, p))
    if "failure" in initial:
        raise ValueError("Unqualified starting graph")
    best = {"id": "initial", "point": p.tolist(), "terms": [], "audit": initial}
    for i in range(search.ROUNDS):
        available = tuple(w for w in allowed if w not in support and w not in blocked)
        if len(available) < search.WIDTH:
            break
        name = f"round-{i:02d}"
        tag = content_hash([key, best, available, arm])
        ranked = locks.stage(
            folder,
            name + "-rank",
            tag,
            partial(
                ranking.propose,
                panel.grid,
                panel.y,
                p,
                support,
                optimize.live(p, pinned),
                available,
                search.WIDTH,
            ),
        )
        before = best["id"]
        scored = {}
        for j, term in enumerate(ranked["chosen"]):
            if term not in available or term in blocked:
                raise ValueError("Outside graph restriction")
            blocked.add(term)
            trial_id = f"{name}-{j}"
            trial = locks.stage(
                folder,
                trial_id,
                content_hash([tag, term]),
                partial(panel.fit, (*support, term), np.r_[p, 0.0], pinned),
            )
            trials.append(trial)
            score = search._loss(trial)
            scored[trial_id] = {
                "term": term,
                "loss": float(score) if np.isfinite(score) else None,
            }
            if score < search._loss(best) - 1e-12 * max(1.0, search._loss(best)):
                best = {
                    "id": trial_id,
                    **{k: trial[k] for k in ("terms", "audit", "point")},
                }
        log.append(
            {
                "before": before,
                "after": best["id"],
                "scores": scored,
                "gap": max(ranked["local_gap"], default=0.0),
                "solved": ranked["solved"],
                "screened": ranked["screened"],
            }
        )
        if best["id"] != before:
            support = tuple(best["terms"])
            p = np.array(best["point"])
            blocked.clear()
    result = search._summary(arm, trials, initial, best, log)
    graph = search.export(base, best["point"], best["terms"])
    new = sorted({edge for k in best["terms"] for edge in added(k)})
    record = sealed_write(
        folder / "selected.json",
        locks.plain(
            {
                "plan": key,
                "choice": result,
                "model": graph,
                "added": new,
                "history": {
                    f.name: sealed_read(f)["artifact_sha256"]
                    for f in sorted(folder.glob("*.json"))
                    if f.name != "selected.json"
                },
            }
        ),
    )
    print(
        path.name, arm, best["audit"]["training_nmse"], best["terms"], new, flush=True
    )
    return record["artifact_sha256"]


def fit(root: Path, original: Path, packet: Path, workers: int) -> dict:
    cold.separate(root, [original, packet])
    text, rows = release.packet(packet)
    parent, design, _ = train.locked(original, text, rows)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"training": parent["artifact_sha256"]}, code)
        jobs = {
            (k, a): (
                root / k / a,
                pin,
                a,
                train.subset(rows, v),
                original / k,
                parent["results"][k]["parent"],
            )
            for k, v in design["assign"].items()
            for a in ARMS
        }
        digests = train.execute(run, jobs, workers)
        if code != identity():
            raise ValueError("Search changed")
        return sealed_write(
            root / "training.json",
            {
                "plan": pin,
                "results": {
                    k: {a: digests[k, a] for a in ARMS} for k in design["assign"]
                },
            },
        )


def locked(root, original, packet):
    text, rows = release.packet(packet)
    start, design, models = train.locked(original, text, rows)
    pin = cold.check_plan(root, {"training": start["artifact_sha256"]}, identity())
    end = sealed_read(root / "training.json")
    if end["plan"] != pin or set(end["results"]) != set(models):
        raise ValueError("Unconfirmed model set")
    for k, answers in end["results"].items():
        if set(answers) != set(ARMS):
            raise ValueError("Missing graph restriction")
        for a, digest in answers.items():
            folder = root / k / a
            out = sealed_read(folder / "selected.json")
            winner = out["choice"]["selected"]
            if (
                out["artifact_sha256"] != digest
                or out["plan"] != pin
                or not set(winner["terms"]) <= set(menu(a))
                or out["model"]
                != search.export(models[k]["parent"], winner["point"], winner["terms"])
            ):
                raise ValueError("Unconfirmed model")
            for path, tag in out["history"].items():
                if (
                    Path(path).name != path
                    or sealed_read(folder / path)["artifact_sha256"] != tag
                ):
                    raise ValueError("Changed search path")
            models[k][a] = out["model"]
    return end, design, models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(fit(a.root, a.fit, a.packet, a.workers)["artifact_sha256"])


if __name__ == "__main__":
    main()
