"""Independent second comparison. Freeze the ancestors of every other target.

Unlike tolerances on peak and RMS errors, this condition also constrains all
secondary dips, tails, and other unmeasured shapes of the model response.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import guard_replay, locks

from . import audit, design, isolation, measure, parents, policy, structure


def implementation():
    folder = Path(__file__).parent
    files = sorted(folder.parent.glob("orion_isolated_response*.py"))
    if not files:
        raise ValueError("Missing isolated solver")
    return {
        "base": policy.implementation(),
        "extra": {
            p.name: content_hash(p.read_text())
            for p in [Path(__file__), folder / "isolation.py", *files]
        },
    }


def _solver(model, rows, *, slot, max_evaluations):
    from scripts import orion_isolated_response

    return orion_isolated_response.solve(
        model, rows, slot=slot, max_evaluations=max_evaluations
    )


def refit(m, rows, ref, pair, allowed, slot, solve=_solver):
    result = policy._attempt(
        m, "isolated", lambda: solve(m, rows, slot=slot, max_evaluations=policy.LIMIT)
    )
    trial = result.pop("model", None)
    if (result["status"] == "fitted") != (trial is not None) or not 0 <= result.get(
        "evaluations", 0
    ) <= policy.LIMIT:
        raise ValueError("Inconsistent isolation fit")
    record = None
    if trial:
        if not isolation.unchanged_except(m, trial, allowed):
            raise ValueError("Unauthorized change in isolated fit")
        test = policy._recheck(trial, "local", slot, "isolated", rows, m, ref, pair)
        record = isolation.record(m, test, pair["target"])
    return {"fit": result, "slot": slot, "record": record}


def best(items):
    return min(
        (t for t in items if t and t["audit"]["eligible"]),
        key=policy.rank,
        default=None,
    )


def compare(m, decision, secondary):
    """Read the locked first comparison without touching any omitted scores."""
    first = decision["experiment"]
    if (
        secondary["parent"] != decision["parent"]
        or secondary["public"] != decision["public"]
    ):
        raise ValueError("Mismatched parent or complement")
    pair = first.get("diagnostic", {}).get("primary")
    if pair != secondary.get("primary"):
        raise ValueError("Witness changed between trials")
    if not pair:
        return {"restricted": None, "existing": None, "strict": None}
    options = [
        isolation.record(m, r, pair["target"])
        for t in first["slots"]
        for r in t["records"]
    ]
    base = best(options)
    isolated = best(x["record"] for x in secondary["attempts"])
    return {"restricted": isolated, "existing": base, "strict": best([base, isolated])}


def _job(job):
    root, path, key, spec, base, method = job
    ex = parents.read(
        base, path.name, key, spec, content_hash(method["base"]["frozen"])
    )
    _, rows = parents.complement(path, spec)
    common = {
        "public": spec["public"],
        "parent": ex["artifact_sha256"],
        "method": content_hash(method),
        "training_only": True,
    }
    with _lock(root):
        plan = locks.pin(root, common, method)
        diagnostic = None
        attempts = []
        allowed = []
        if ex["route"] != "abstain" and ex["engine"] in guard_replay.LEGACY:
            _, (model,) = guard_replay.issued(ex["payload"])
            signal = locks.stage(
                root, "diagnostic", plan, lambda: audit.finding(model, rows)
            )
            diagnostic = signal["primary"]
            if diagnostic:
                ref, curves = audit.baseline(model, rows)
                if diagnostic != measure.priorities(ref)[0]:
                    raise ValueError("Different fitting pair")
                ref["curves"] = list(curves.values())
                allowed = structure.isolated(model, rows, diagnostic["target"])
                if allowed:
                    for index in range(design.SLOTS):
                        item = locks.stage(
                            root,
                            f"i{index}",
                            plan,
                            lambda index=index: refit(
                                model, rows, ref, diagnostic, allowed, index
                            ),
                        )
                        if item["slot"] != index:
                            raise ValueError("Wrong solver slot")
                        attempts.append(item)
        receipt = sealed_write(
            root / "isolated.json",
            common
            | {
                "plan": plan,
                "primary": diagnostic,
                "permitted": allowed,
                "attempts": attempts,
            },
        )
    return path.name, key, receipt["artifact_sha256"], len(attempts)


def run(root: Path, paths: list[Path], base: Path, workers: int = 1):
    cases = parents.manifest(paths)
    code = implementation()
    with _lock(root):
        plan = locks.pin(root, {"cases": cases}, code)
        jobs = [
            (root / p.name / k, p, k, spec, base, code)
            for p in sorted(paths)
            for k, spec in cases[p.name].items()
        ]
        results = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(_job, j) for j in jobs]
            for i, x in enumerate(as_completed(pending), 1):
                name, k, digest, num = x.result()
                results.setdefault(name, {})[k] = digest
                if num or i % 10 == 0:
                    print(f"{i}/{len(jobs)} {name} {k} fits {num}", flush=True)
        if code != implementation() or cases != parents.manifest(paths):
            raise ValueError("Changed fitting experiment")
        return sealed_write(
            root / "locked.json",
            {
                "training_only": True,
                "cases": cases,
                "plan": plan,
                "method": content_hash(code),
                "results": results,
            },
        )


def verified(root: Path, paths: list[Path], stamp: dict):
    lock = sealed_read(root / "locked.json")
    cases = parents.manifest(paths)
    if (
        cases != lock["cases"]
        or cases != stamp["cases"]
        or lock["training_only"] is not True
        or content_hash(implementation()) != lock["method"]
        or lock["plan"] != sealed_read(root / "plan.json")["artifact_sha256"]
    ):
        raise ValueError("Invalid isolated comparison")
    for name, case in cases.items():
        for k, spec in case.items():
            decision = sealed_read(root / name / k / "isolated.json")
            if (
                lock["results"][name][k] != decision["artifact_sha256"]
                or decision["public"] != spec["public"]
                or decision["method"] != lock["method"]
            ):
                raise ValueError("Changed isolated decision")
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parents", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    print(run(args.root, args.paths, args.parents, args.workers)["artifact_sha256"])
