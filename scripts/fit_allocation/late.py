"""Give the last six fits exactly the numerical third-round parent."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.transfer_hybrid import fit, screen, train
from scripts.transfer_hybrid import records as r

from . import calibrate, contest, freeze, issue, market, profiles, study

CORE = market.BUDGET - market.WIDTH
SHARED = CORE + screen.PROTECTED
OLD = "dba1f90e85c984dca0d4b78ed4e1fb56a9d6ab1ddb5806240ceacc6fdd10af89"
PLAN = Path(__file__).resolve().parents[2] / "docs/PHASE_C_FIT_ALLOCATION_PARENT.md"
REG = "d53b281c19e05e3adef173a7cec05007b41cbe6d56914bdde47906647db5aacf"


def operate(
    backend: profiles.Live, guided: bool, cap: int | None = None
) -> market.Market:
    """An intervention on the last menu only. Never change the earlier parents."""
    s = market.Market(backend)
    for i in range(market.BUDGET):
        if cap is not None and s.calls == cap:
            break
        if i == CORE and guided:
            d, h = s.cursors
            if d.index or d.depth * market.WIDTH != i or h.position:
                raise ValueError("Missing common parent")
            h.depth = d.depth
            h.parent = d.parent
            h.position = d.position
            h.best = d.best
        side = market.H if i >= CORE and guided else market.D
        if not s.step(side, None if cap is None else cap - s.calls):
            raise ValueError("Exhausted candidates")
    if cap is not None and s.calls != cap:
        raise ValueError("Different trial cost")
    return s


def fit_all(data: r.Training, options: dict, anchor: dict) -> dict:
    """Use all 24 candidates and also compare at the smallest realized trial count."""
    engine = fit.Engine(data)
    engines = {k: profiles.Live(engine, options[k]) for k in train.POLICIES}
    models = {}
    refits = {}
    result = {}
    cap = None
    for kind in ("complete", "prefix"):
        cases = {}
        paths = {k: operate(e, k != "D", cap) for k, e in engines.items()}
        base = paths["D"].log
        for k, s in paths.items():
            matched = min(SHARED, len(base))
            if len(s.log) < matched or any(
                (a.offer, a.paid, a.hypothesis) != (b.offer, b.paid, b.hypothesis)
                for a, b in zip(s.log[:matched], base[:matched], strict=True)
            ):
                raise ValueError("Different numerical prefix")
            best = contest.winner(s, engine, refits)
            key = ids.content_hash(best)
            models[key] = best
            extra = sum(v.offer.key not in paths["D"].paid for v in s.log)
            cases[k] = contest.counts(s) | {
                "model": key,
                "ledger": contest.ticket(s),
                "internal": [
                    None if v.hypothesis is None else v.hypothesis.selection
                    for v in s.log
                ],
                "minimum": s.best,
                "new_fits": extra,
                "equation": ids.content_hash([best["pick"]["terms"], best["refit"]]),
            }
            if kind == "complete":
                if k == "D":
                    contest.verify_anchor(s, cases[k], anchor, best)
                if (
                    len(s.log) != market.BUDGET
                    or extra > market.BUDGET - SHARED
                    or any(
                        x.offer.key[0] != base[CORE].offer.key[0] for x in s.log[CORE:]
                    )
                ):
                    raise ValueError("Unmatched final round")
        result[kind] = cases
        cap = min(s.calls for s in paths.values())
    return result | {"models": models, "matched": cap}


def _one(args):
    folder, dest, key, spec, pin, choices, meta, redo = args
    path = dest / "final-round" / (key + ".json")
    if path.exists() and not redo:
        row = ids.read(path, read_json(path)[ids.DIGEST])
        if row["context"] != meta:
            raise ValueError("Unrelated final round")
    else:
        data = r.training(folder, key, spec)
        anchor = ids.read(folder / "decisions" / (key + ".json"), pin)["primary"]["D"]
        result = fit_all(data, choices, anchor)
        row = ids.write(
            path,
            result
            | {
                "context": meta,
                "constant": float(data.full.y.mean()),
                "variance": float(data.full.y.var()),
                "scale": data.split()[0].rms.tolist(),
            },
        )
    arrays, err = issue.predict(row, r.request(folder, key, spec))
    return key, {
        "selection": row[ids.DIGEST],
        "issues": err,
        "forecast": r.save(path.with_suffix(".npz"), **arrays),
    }


def panels(root, earlier, lock):
    if earlier is not None and lock == OLD:
        return {"development": (earlier, root / "development", OLD)}
    if earlier is None and lock != OLD:
        return {
            k: (*freeze.paths(root, k), v["allocation"])
            for k, v in freeze.verify(root, lock).items()
        }
    raise ValueError("Do not mix old and new cases")


def run(root: Path, lock: str, earlier: Path | None, workers=1, redo=False) -> str:
    if ids.sha(PLAN) != REG or not 1 <= workers <= 12:
        raise ValueError("Different last-round plan")
    context = {"lock": lock, "plan": REG, "source": ids.sha(Path(__file__))}
    outputs = {}
    for tag, (data, dest, pin) in panels(root, earlier, lock).items():
        enrollment, book = study.checked(data, dest, pin)
        _, records = train.open_run(data, enrollment["design"], enrollment["reference"])
        if earlier is not None and records[ids.DIGEST] != calibrate.HISTORY:
            raise ValueError("Different development sample")
        states, forms = train.verified_proposals(
            data, enrollment["design"], records["states"], records["forms"]
        )
        jobs = [
            (
                data,
                dest,
                k,
                v,
                records["results"][k],
                train.policies(k, states, forms),
                context | {"batch": tag, "key": k},
                redo,
            )
            for k, v in sorted(book["cases"].items())
        ]
        if workers == 1:
            outputs[tag] = dict(map(_one, jobs))
        else:
            with ProcessPoolExecutor(workers) as pool:
                outputs[tag] = dict(pool.map(_one, jobs))
    goal = root / "development" if earlier else root
    return ids.write(goal / "final-round.json", context | {"panels": outputs})[
        ids.DIGEST
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock")
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()
    print(run(args.root, args.lock, args.earlier, args.workers, args.redo))
