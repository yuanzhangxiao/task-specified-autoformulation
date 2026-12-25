"""Deploy a single allocation without a library of other fits, then verify the bill."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.transfer_hybrid import fit, train
from scripts.transfer_hybrid import records as r

from . import calibrate, contest, market, profiles, study


def select(data: r.Training, proposal: fit.Proposal, rule: dict) -> dict:
    """Run exactly one policy from a cold start on a verified proposal and training."""
    e = fit.Engine(data)
    access = contest.Meter(profiles.Live(e, proposal))
    path = market.execute(access, rule)
    chosen = contest.winner(path, e, {})
    bill = contest.counts(path) | contest.opened(access)
    if (
        len(e.solved) != bill["slots"]
        or len(e.solved) > market.BUDGET
        or sum(v.evaluations for v in e.solved.values()) != bill["trials"]
        or set(e.solved) != set(path.paid)
    ):
        raise ValueError("Uncharged numerical search")
    return {
        "scale": e.training.rms.tolist(),
        "constant": float(e.full.y.mean()),
        "variance": float(e.full.y.var()),
        "result": chosen,
        "receipt": bill
        | {
            "ledger": contest.ticket(path),
            "minimum": path.best,
            "model": ids.content_hash(chosen),
        },
    }


def verify(record: dict, key: str, alone: dict):
    """Require exact equality of the bill, branch history, parameters and scores."""
    entry = record["complete"][key]
    model = record["models"][entry["model"]]
    if (
        any(record[k] != alone[k] for k in ("scale", "constant", "variance"))
        or alone["result"] != model
        or any(entry[k] != v for k, v in alone["receipt"].items())
    ):
        raise ValueError("Independent execution diverged")


def _one(job):
    data, dest, key, spec, pin, proposals, rules, context, redo = job
    out = dest / "standalone" / f"{key}.json"
    if out.exists() and not redo:
        entry = ids.read(out, read_json(out)[ids.DIGEST])
        if entry["context"] != context:
            raise ValueError("Conflicting independent replay")
        return key, entry[ids.DIGEST]
    raw = ids.read(dest / "allocation" / f"{key}.json", pin)
    sample = replace(r.training(data, key, spec), description="Unknown", dt=1.0)
    details = {}
    for name, (policy, rule) in rules.items():
        result = select(sample, proposals[policy], rule)
        verify(raw, name, result)
        details[name] = ids.content_hash(result)
    rec = ids.write(out, {"checks": details, "context": context})
    return key, rec[ids.DIGEST]


def run(data: Path, dest: Path, folder: Path, pin: str, workers: int = 1, redo=False):
    if not 1 <= workers <= 12:
        raise ValueError("Worker count")
    allocation, book = study.checked(data, dest, pin)
    _, record = train.open_run(data, allocation["design"], allocation["reference"])
    ss, ff = train.verified_proposals(
        data, allocation["design"], record["states"], record["forms"]
    )
    groups, plans = calibrate.open_policies(folder, study.POLICY_PIN)
    scope = study.scopes(
        groups, book, data, allocation["design"] == calibrate.DEVELOPMENT
    )
    if scope != allocation["scopes"]:
        raise ValueError("Policy fold changed")
    context = {"allocation": pin, "control": ids.sha(Path(__file__))}
    tasks = []
    for key, spec in sorted(book["cases"].items(), reverse=True):
        options = train.policies(key, ss, ff)
        rules = {}
        for arm in calibrate.ARMS:
            fit_rules = contest.policies(plans[arm][scope[key]])
            for seed in r.SEEDS:
                for m in ("learned", "s18", "guarded", "race"):
                    rules[contest.key(arm, seed, m)] = (
                        train.name(arm, seed),
                        fit_rules[m],
                    )
        tasks.append(
            (
                data,
                dest,
                key,
                spec,
                allocation["cases"][key],
                options,
                rules,
                context | {"key": key},
                redo,
            )
        )
    if workers == 1:
        cases = dict(map(_one, tasks))
    else:
        with ProcessPoolExecutor(workers) as pool:
            cases = dict(pool.map(_one, tasks))
    return ids.write(dest / "standalone.json", context | {"cases": cases})[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "dest", "calibration"):
        cli.add_argument(n, type=Path)
    cli.add_argument("allocation")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--redo", action="store_true")
    a = cli.parse_args()
    print(run(a.data, a.dest, a.calibration, a.allocation, a.workers, a.redo))
