"""Forecast every leaf of the frozen trees without reading the held-out responses."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.transfer_hybrid import fit, train
from scripts.transfer_hybrid import records as r

from . import calibrate, contest, freeze, issue, lattice, market, profiles, study

KINDS = ("learned", "guarded")
PLAN = Path(__file__).resolve().parents[2] / "docs/PHASE_C_FIT_ALLOCATION_ROUTING.md"


def leaves(tree: dict) -> set[tuple[int, ...]]:
    """All possible action sequences, with no information about the current task."""
    if "ask" in tree:
        return leaves(tree["yes"]) | leaves(tree["no"])
    return (
        {(tree["d"], *x) for x in leaves(tree["next"])}
        if "next" in tree
        else {(tree["d"],)}
    )


def static(counts: tuple[int, ...]) -> dict:
    """A fixed sequence of numerical-first blocks, no feedback."""
    if len(counts) != lattice.ROUNDS or any(not 0 <= x <= market.WIDTH for x in counts):
        raise ValueError("Different block budget")
    node = {"d": counts[-1]}
    for k in reversed(counts[:-1]):
        node = {"d": k, "next": node}
    return node


def code(counts) -> str:
    return "-".join(map(str, counts))


def alternatives(data: r.Training, reference: dict, fitted: dict, plans: dict) -> dict:
    """Replay all schedules from the two ordered logs. No candidate gets a new fit."""
    engine = fit.Engine(data)
    refits = {}
    rows = {}
    models = {}
    for arm in calibrate.ARMS:
        for seed in r.SEEDS:
            guide = train.name(arm, seed)
            backend = profiles.Archive(data, reference["D"], reference[guide])
            for algorithm in KINDS:
                name = contest.key(arm, seed, algorithm)
                seen = fitted["complete"][name]
                ticket = seen["ledger"]
                actual = code(x["d"] for x in ticket["policy"])
                route = {}
                for counts in sorted(leaves(plans[arm][algorithm]["policy"])):
                    s = market.execute(backend, static(counts))
                    result = contest.winner(s, engine, refits)
                    model = ids.content_hash(result)
                    models[model] = result
                    schedule = code(counts)
                    if len(s.log) != market.BUDGET:
                        raise ValueError("Different fit budget")
                    if schedule == actual and (
                        model != seen["model"]
                        or s.best != seen["minimum"]
                        or any(
                            contest.ticket(s)[k] != ticket[k]
                            for k in ("order", "charges")
                        )
                    ):
                        raise ValueError("Online decision differs from static replay")
                    route[schedule] = {
                        "model": model,
                        "trials": s.calls,
                        "minimum": s.best,
                        "guided": sum(x.side for x in s.log),
                    }
                if actual not in route:
                    raise ValueError("Unknown schedule")
                rows[name] = {"chosen": actual, "available": route}
    if engine.solved:
        raise ValueError("Unexpected numerical search")
    return {"rows": rows, "models": models}


def run(root: Path, lock: str, redo=False) -> str:
    """Read the training and command files only. Authenticate the effective policies."""
    batches = freeze.verify(root, lock)
    _, trees = calibrate.open_policies(root / "calibration", study.POLICY_PIN)
    plans = {k: v[calibrate.FULL] for k, v in trees.items()}
    identity = {
        "lock": lock,
        "implementation": ids.sha(Path(__file__)),
        "plan": ids.sha(PLAN),
    }
    records = {}
    for label, info in batches.items():
        data, dest = freeze.paths(root, label)
        main, book = study.checked(data, dest, info["allocation"])
        origin = ids.read(data / "decisions.json", info["reference"])
        keys = {}
        for key, spec in sorted(book["cases"].items()):
            meta = identity | {"label": label, "key": key}
            folder = dest / "schedules"
            path = folder / (key + ".json")
            fitted = ids.read(dest / "allocation" / (key + ".json"), main["cases"][key])
            if path.exists() and not redo:
                outcome = ids.read(path, read_json(path)[ids.DIGEST])
                if outcome["context"] != meta:
                    raise ValueError("Conflicting schedule")
            else:
                reference = ids.read(
                    data / "decisions" / (key + ".json"), origin["results"][key]
                )
                proposed = alternatives(
                    r.training(data, key, spec), reference["primary"], fitted, plans
                )
                outcome = ids.write(path, proposed | {"context": meta})
            vals, issues = issue.predict(
                fitted | {"models": outcome["models"]}, r.request(data, key, spec)
            )
            digest = r.save(folder / (key + ".npz"), **vals)
            keys[key] = {
                "selection": outcome[ids.DIGEST],
                "predictions": digest,
                "issues": issues,
            }
        records[label] = keys
    return ids.write(root / "schedules.json", identity | {"panels": records})[
        ids.DIGEST
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock")
    parser.add_argument("--redo", action="store_true")
    p = parser.parse_args()
    print(run(p.root, p.lock, p.redo))
