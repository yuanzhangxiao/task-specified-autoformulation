"""Lock the single-switch sensitivity before scoring any prospective trajectory."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.transfer_hybrid import fit, train
from scripts.transfer_hybrid import records as r

from . import calibrate, contest, issue, market, profiles, stopping, study

STOP = "6f7e8061111e9cd987e36cdcfe0250ad0cc389615c24a9559088c13eb643d2e5"


def select(data, proposals, trees, policies, row):
    """The dynamic stopping choice must match a fully charged, preissued split."""
    choices = {}
    todo = {}
    solver = fit.Engine(data)
    ordinary = profiles.Live(solver, fit.EMPTY)
    todo["D"] = (ordinary, {"split": market.BUDGET}, None)
    full = row["complete"]
    # Charge the full numerical reference too, even if no other arm finishes it.
    anchor = market.execute(ordinary, todo["D"][1])
    if contest.ticket(anchor) != full["D"]["ledger"]:
        raise ValueError("Different reference bill")
    cap = full["D"]["trials"]
    for v in calibrate.ARMS:
        tree, regular = trees[v]["policy"], policies[v]["learned"]["policy"]
        for seed in r.SEEDS:
            leg = train.name(v, seed)
            live = profiles.Live(solver, proposals[leg])
            paid, k = stopping.execute(live, tree)
            label = "D" if k == market.BUDGET else contest.key(v, seed, f"s{k:02d}")
            champ = contest.winner(paid, solver, {})
            if ids.content_hash(champ) != full[label]["model"] or any(
                full[label][field] != x for field, x in contest.counts(paid).items()
            ):
                raise ValueError("Live switch differs from funded split")
            choices[leg] = {
                "at": k,
                "source": label,
                "order": contest.ticket(paid)["order"],
                "trials": paid.calls,
                "guided": full[label]["guided"],
                "sponsored": full[label]["sponsored"],
            }
            todo[leg + "_switch"] = (live, tree, k)
            cap = min(cap, paid.calls)
            for name, rule in (("s18", {"split": 18}), ("learned", regular)):
                ident = contest.key(v, seed, name)
                compare = market.execute(live, rule)
                if contest.ticket(compare) != full[ident]["ledger"]:
                    raise ValueError("Comparison bill mismatch")
                todo[ident] = (live, rule, None)
                cap = min(cap, compare.calls)
    models = {}
    prefix = {}
    for name, (backend, rule, k) in todo.items():
        if k is not None:
            path, _ = stopping.execute(backend, rule, cap)
            replay = market.execute(backend, {"split": k}, limit=cap)
            if path.log != replay.log:
                raise ValueError("Adaptive cut leaked")
        else:
            path = market.execute(backend, rule, limit=cap)
        if path.calls != cap:
            raise ValueError("Unmatched actual trials")
        chosen = contest.winner(path, solver, {})
        model_id = ids.content_hash(chosen)
        models[model_id] = chosen
        prefix[name] = {"model": model_id, "slots": len(path.log), "trials": path.calls}
    return {"selected": choices, "cap": cap, "prefix": prefix, "models": models}


def _run(job):
    data, dest, key, spec, pin, proposals, stop, plans, meta, redo = job
    loc = dest / "stopping" / (key + ".json")
    row = ids.read(dest / "allocation" / (key + ".json"), pin)
    if loc.exists() and not redo:
        chosen = ids.read(loc, read_json(loc)[ids.DIGEST])
        if chosen["context"] != meta:
            raise ValueError("Different switch experiment")
    else:
        result = select(r.training(data, key, spec), proposals, stop, plans, row)
        chosen = ids.write(loc, result | {"context": meta})
    # Forecast all models selected under the secondary common trial counts.
    cmd = r.request(data, key, spec)
    arrays, bad = issue.predict(row | {"models": chosen["models"]}, cmd)
    sha = r.save(dest / "stopping" / (key + ".npz"), **arrays)
    return key, {"selection": chosen[ids.DIGEST], "forecasts": sha, "issues": bad}


def run(
    data: Path, dest: Path, folder: Path, allocation: str, workers: int = 1, redo=False
):
    if not 1 <= workers <= 12:
        raise ValueError("Worker count")
    index, book = study.checked(data, dest, allocation)
    _, record = train.open_run(data, index["design"], index["reference"])
    states, forms = train.verified_proposals(
        data, index["design"], record["states"], record["forms"]
    )
    known, tree = calibrate.open_policies(folder, study.POLICY_PIN)
    cut = study.scopes(known, book, data, index["design"] == calibrate.DEVELOPMENT)
    if index["scopes"] != cut:
        raise ValueError("Wrong switch cohort")
    rules = ids.read(folder.parent / "stop.json", STOP)
    if rules["source"] != calibrate.version("stopping"):
        raise ValueError("Stopping rule changed")
    meta = {
        "allocation": allocation,
        "calibration": STOP,
        "source": ids.sha(Path(__file__)),
        "forecast_module": ids.sha(Path(issue.__file__)),
    }
    jobs = []
    for k, spec in sorted(book["cases"].items()):
        params = {v: tree[v][cut[k]] for v in calibrate.ARMS}
        extra = {v: rules["rules"][v][cut[k]] for v in calibrate.ARMS}
        jobs.append(
            (
                data,
                dest,
                k,
                spec,
                index["cases"][k],
                train.policies(k, states, forms),
                extra,
                params,
                meta | {"key": k},
                redo,
            )
        )
    if workers == 1:
        out = dict(map(_run, jobs))
    else:
        with ProcessPoolExecutor(workers) as pool:
            out = dict(pool.map(_run, jobs))
    return ids.write(dest / "stopping.json", meta | {"cases": out})[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "dest", "calibration"):
        p.add_argument(field, type=Path)
    p.add_argument("allocation")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    print(run(a.data, a.dest, a.calibration, a.allocation, a.workers, a.redo))
