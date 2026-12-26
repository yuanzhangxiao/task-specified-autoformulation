"""Apply the same revision to six analytic controls with unseen schedules."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import integrate, nominate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import determine, examples, loss, proposals, selection, serve, study

PLAN = ids.PROJECT / "docs/PHASE_C_PROCESS_CONTROLS.md"
ARMS = ("recheck", "control", "combined")


def execute(root, b, d, jobs, contrasts, plan, verify):
    receipts = {}
    for label, opt in sorted(jobs.items()):
        args = root, b, d, plan, label, opt, contrasts, verify
        _, pin = study.execute(args)
        receipts[label] = ids.read(root / (label + ".json"), pin)
    return receipts


def search(root: Path, b, rows, scope: dict, pin: str, verify=False):
    """No simulator or new schedule arguments. Refits retain the original choices."""
    data = integrate.Data.prepare(b, rows)
    _, opts, assignments = nominate.deterministic(b, data, None)
    first = locks.plain(
        {k: asdict(opts[k]) | {"focus": False} for k in assignments["D"]}
    )
    plan = ids.write(
        root / "first.json",
        {
            "binding": ids.content_hash([b.task.model_dump(mode="json"), rows, scope]),
            "plan": pin,
            "first": first,
        },
    )[ids.DIGEST]
    previous = execute(root, b, data, first, [], plan, verify)
    more, trace = proposals.nominate_all(b, data, rows, previous, scope)
    pairs = loss.projections(b, rows, scope["process"])
    step = ids.write(
        root / "extra.json",
        locks.plain(
            {
                "plan": plan,
                "retained": {k: v[ids.DIGEST] for k, v in previous.items()},
                "added": more,
                "contrasts": pairs,
                "trace": trace,
            }
        ),
    )
    new = execute(
        root, b, data, step["added"], step["contrasts"], step[ids.DIGEST], verify
    )
    all_fits = previous | new
    eligible = {
        k: determine.evaluate(b, data, rows, v, k, scope)
        for k, v in all_fits.items()
        if not v["result"]["issues"]
    }
    groups = selection.decisions(
        set(previous) & eligible.keys(),
        eligible,
        selection.partition(new, bool(pairs)),
        True,
    )
    primary = {k: groups[k]["primary"] for k in ARMS}
    selected = {c["key"] for c in primary.values()} - {"numerical_only"}
    return ids.write(
        root / "selected.json",
        locks.plain(
            {
                "plan": step[ids.DIGEST],
                "added": {k: v[ids.DIGEST] for k, v in new.items()},
                "settings": data.info,
                "choices": primary,
                "models": {k: asdict(eligible[k]["process"]) for k in selected},
                "records": {k: all_fits[k] for k in selected},
            }
        ),
    )


def fit_case(args):
    root, kind, outside, pin, verify = args
    b, scope = examples.contract(kind)
    rows = examples.series(kind, outside)
    rec = search(root, b, rows, scope, pin, verify)
    return rec[ids.DIGEST]


def compare(folder: Path, name: str, kind: str, outside: bool, chosen: str):
    entry = ids.read(folder / "selected.json", chosen)
    b, _ = examples.contract(kind)
    replies = []
    for pattern in examples.NEW:
        q = examples.schedule(kind, pattern)
        value = q["initial"]["signal"]
        parent = {
            "predicted": {"signal": [value] * len(q["time"])},
            "fallback": True,
            "design": ids.content_hash(q),
        }
        replies.append(serve.answer(b, entry, q, parent))
    commitment = ids.write(
        folder / "predictions.json",
        locks.plain({"fitting": chosen, "responses": replies}),
    )
    scores = {k: [] for k in ARMS}
    for v, pattern in zip(commitment["responses"], examples.NEW, strict=True):
        q = examples.schedule(kind, pattern)
        if v["design"] != ids.content_hash(q):
            raise ValueError("Unexpected schedule")
        targets = examples.generate(kind, outside, q)
        for arm, cell in v["forecasts"].items():
            predicted = cell["curve"]["targets"]["signal"]
            error = (np.array(predicted) - targets) / entry["settings"]["sd"]["signal"]
            scores[arm].append(
                {
                    "loss": float(np.mean(error[1:] ** 2)),
                    "fallback": cell["curve"]["fallback"],
                }
            )
    summary = {}
    for g, v in entry["choices"].items():
        model = entry["records"].get(v["key"])
        opt = model["option"] if model else {}
        summary[g] = v | {
            "forecast": float(np.mean([r["loss"] for r in scores[g]])),
            "fallbacks": sum(r["fallback"] for r in scores[g]),
            "family": opt.get("family", opt.get("label")),
        }
    print(name, {g: round(v["forecast"], 8) for g, v in summary.items()}, flush=True)
    return ids.write(
        folder / "scores.json",
        {
            "predictions": commitment[ids.DIGEST],
            "events": scores,
            "summary": summary,
            "outside": outside,
            "claim": kind,
        },
    )


def run(folder: Path, workers=2, verify=False):
    if type(workers) is not int or workers < 1:
        raise ValueError("Need positive worker count")
    with _lock(folder), ProcessPoolExecutor(workers) as pool:
        sources = study.fingerprint((examples, nominate, serve))
        pin = ids.write(
            folder / "plan.json",
            {
                "sources": sources,
                "script": ids.sha(Path(__file__)),
                "protocol": ids.sha(PLAN),
                "method": selection.protocol("typed", "new"),
            },
        )[ids.DIGEST]
        assignments = {
            f"{kind}-{i}": (kind, bool(i)) for kind in examples.CASES for i in range(2)
        }
        jobs = [
            (folder / name, kind, different, pin, verify)
            for name, (kind, different) in assignments.items()
        ]
        fits = dict(zip(assignments, pool.map(fit_case, jobs), strict=True))
        sealed = ids.write(folder / "selection.json", {"plan": pin, "fits": fits})
        results = {}
        for name, (kind, different) in assignments.items():
            scores = compare(folder / name, name, kind, different, fits[name])
            results[name] = scores[ids.DIGEST]
        return ids.write(
            folder / "manifest.json",
            {"selection": sealed[ids.DIGEST], "results": results},
        )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(run(a.folder, a.workers, a.verify))
