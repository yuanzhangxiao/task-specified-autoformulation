"""Train-only choice between an entire frozen system and a revised early graph."""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.protected_rehearsal import policy, predict

from . import chain, early, replay, train, worker

PLAN = ids.PROJECT / "docs/PHASE_C_LATENT_PORTFOLIO_CHECK.md"


def sources() -> dict:
    return {
        "plan": ids.sha(PLAN),
        "code": ids.sha(Path(__file__)),
        "base": train.sources(),
        "revision": chain.sources(),
    }


def decision(original: dict, challenger: dict) -> dict:
    """Record a point-loss diagnostic and the unchanged, stricter safeguard."""
    if original["problems"] or "report" not in original:
        raise ArithmeticError("Need a verified incumbent")
    old = original["report"]["nmse"]
    new = challenger.get("report", {}).get("nmse")
    if not math.isfinite(old) or (new is not None and not math.isfinite(new)):
        raise ArithmeticError("Nonfinite comparison")
    issues = policy.guard(challenger, [{"review": original}])
    smaller = new is not None and new < old and not challenger["problems"]
    if not issues and not smaller:
        raise ValueError("Inconsistent training safeguards")
    return {
        "incumbent_nmse": old,
        "alternative_nmse": new,
        "issues": issues,
        "lower": smaller,
        "protected": not issues,
    }


def compare(saved: dict, study, proof: dict, incumbent: dict) -> dict:
    """Check both mathematical realizations in identical target coordinates."""
    rule = saved.get("rule")
    if not rule:
        return decision(incumbent, {"problems": ["no_model"]})
    rec = saved["record"]
    if saved["proof"] != proof or saved["scales"] != study.scales:
        raise ValueError("Different public constraints or training scales")
    team, graph = predict.bind(rec, rule, proof, [inputs(r) for r in study.rows])
    if graph != saved["graph"] or list(team.law.targets) != list(
        study.team.law.targets
    ):
        raise ValueError("Different effective graph or target order")
    other = replace(study, team=team, record=rec)
    n = rule["parts"]
    check = other.review(rule["model"], {"fine": n, "check": n // 2})
    row = decision(incumbent, check)
    if row["alternative_nmse"] is not None and not math.isclose(
        row["alternative_nmse"], saved["metrics"]["nmse"], abs_tol=1e-12, rel_tol=1e-10
    ):
        raise ArithmeticError("Challenger replay changed")
    return row


def one(
    path: Path, folder: Path, name: str, pin: str, task: dict, info: dict, choices: dict
):
    key = content_hash([pin, name, task["binding"][ids.DIGEST], choices])
    dest = folder / name
    with _lock(dest):

        def run():
            study, proof, _, _, incumbent, _ = train.base(name, info, task)
            rows, seen = {}, {}
            for arm, choice in choices.items():
                if not choice:
                    rows[arm] = decision(incumbent, {"problems": ["no_model"]})
                    continue
                tag = choice["checkpoint"]
                if tag not in seen:
                    saved = chain.check(path / name, tag, choice["receipt"])
                    seen[tag] = compare(saved, study, proof, incumbent)
                rows[arm] = seen[tag]
            return rows

        rows = locks.stage(dest, "compared", key, run)
        print(
            name, [(k, v["lower"], v["protected"]) for k, v in rows.items()], flush=True
        )
        return content_hash({"plan": key, "value": rows})


def plan(method, initial, recovered, revision):
    return {
        "method": method[ids.DIGEST],
        "inputs": [initial, recovered, revision],
        "sources": sources(),
    }


def learn(root: Path, initial: str, recovered: str, revision: str, workers: int):
    method = design.method()
    models = list(worker.MODELS)
    first = early.read(root / "early", method, initial, models)
    recovered_set = replay.read(root / "recovery", method, initial, recovered, models)
    revised = chain.read(root / "chain", method, recovered, revision, models)
    if (
        first["cases"].keys() != revised["cases"].keys()
        or recovered_set["cases"].keys() != revised["cases"].keys()
    ):
        raise ValueError("Changed construction cohort")
    roster = design.roster(design.ROOT, method)
    dest = root / "portfolio"
    with _lock(dest):
        cfg = plan(method, initial, recovered, revision)
        pin = ids.write(dest / "plan.json", cfg)[ids.DIGEST]
        cases = execute(
            one,
            {
                k: (root / "chain", dest, k, pin, method["tasks"][k], roster[k], v)
                for k, v in revised["cases"].items()
            },
            workers,
        )
        if cfg["sources"] != sources():
            raise ValueError("Changed training policy")
        return ids.write(dest / "sealed.json", {"plan": pin, "cases": cases})


def read(root: Path, method: dict, commitments: list[str], seal: str, revisions: dict):
    record = ids.read(root / "sealed.json", seal)
    cfg = plan(method, *commitments)
    if (
        ids.read(root / "plan.json", record["plan"])
        != cfg | {ids.DIGEST: record["plan"]}
        or record["cases"].keys() != revisions.keys()
    ):
        raise ValueError("Different portfolio or study")
    results = {}
    for name, digest in record["cases"].items():
        item = ids.read(root / name / "compared.json", digest)
        expected = content_hash(
            [
                record["plan"],
                name,
                method["tasks"][name]["binding"][ids.DIGEST],
                revisions[name],
            ]
        )
        if item["plan"] != expected or item["value"].keys() != revisions[name].keys():
            raise ValueError("Changed portfolio pairing")
        results[name] = item["value"]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("initial")
    parser.add_argument("recovered")
    parser.add_argument("revision")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(
        learn(args.root, args.initial, args.recovered, args.revision, args.workers)[
            ids.DIGEST
        ]
    )
