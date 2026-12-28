"""Fit the nominated process graphs with an immutable, resumable first budget."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.flow_verifier import public
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.process_evidence import loss
from scripts.verification_feedback import revise, solver

from . import construct, inputs


def sources() -> dict:
    """Bind enrollment, sketches, graph search, numerical fitting and verification."""
    paths = [
        Path(p)
        for p in (
            __file__,
            construct.__file__,
            inputs.__file__,
            delivery.__file__,
            worker.__file__,
        )
    ]
    return revise.sources() | {
        "construction": {str(p.relative_to(ids.PROJECT)): ids.sha(p) for p in paths}
    }


def workspace(packet: Path, dest: Path, verify: bool, proof: str) -> None:
    if dest.resolve().is_relative_to(packet.resolve()):
        raise ValueError("Keep checkpoints outside the public packet")
    if dest.is_symlink() or (
        dest.exists() and any(p.is_symlink() for p in dest.rglob("*"))
    ):
        raise ValueError("No linked results")
    if verify and (not (dest / proof).is_file() or not (dest / "plan.json").is_file()):
        raise ValueError("No completed result to verify")


def receipt(
    problem: inputs.Problem, folder: Path, stamp: str, recipe: dict, verify: bool
) -> dict:
    """If only a timing receipt survived, require an exact numerical replay."""
    path = folder / f"{stamp}.json"
    timing = folder / "times" / path.name

    def solve() -> dict:
        return solver.evaluate(problem.data, problem.context, recipe)

    if not verify and not path.exists() and timing.is_file():
        old = sealed_read(timing)
        payload = solve() | {"plan": stamp}
        if ids.content_hash(payload) != old["fit"]:
            raise ValueError("Numerical reconstruction differs from timing receipt")
        return ids.write(path, payload)
    return solver.cached(folder, stamp, solve, verify=verify)


def start(
    problem: inputs.Problem,
    packet: Path,
    request: Path,
    dest: Path,
    *,
    verify: bool = False,
) -> dict:
    """Record every start. Charge duplicate nominations even on a cache hit."""
    workspace(packet, dest, verify, "pool.json")
    method = sources()
    with _lock(dest):
        pin = locks.pin(dest, problem.identity, method)
        roster = construct.nominate_all(problem)
        prev = revise.record(dest, "nominations", {"plan": pin, **roster}, verify)
        costs = {}
        accepted = {}
        for name in sorted(roster["slots"], reverse=verify):
            recipe = solver.recipe(roster["slots"][name])
            stamp = ids.content_hash([prev, recipe])
            row = receipt(problem, dest / "receipts", stamp, recipe, verify)
            solver.check(row, recipe, stamp)
            result = row["result"]
            costs[name] = {
                "stamp": stamp,
                "receipt": row[ids.DIGEST],
                "issues": result["issues"],
                "calls": row["diagnostic"]["calls"],
                "loss": result.get("loss"),
                "assessment": row["assessment"] and row["assessment"]["grade"],
            }
            if not result["issues"]:
                accepted[name] = public.fitted(row)
        if (
            inputs.fingerprint(packet, request) != problem.identity
            or method != sources()
        ):
            raise ValueError("Inputs or implementation changed during fitting")
        pool = {
            "plan": pin,
            "nominations": prev,
            "budget_per_start": loss.LIMIT,
            "charged": len(costs),
            "computed": len({r["stamp"] for r in costs.values()}),
            "costs": costs,
            "eligible": len(accepted),
            "trials": accepted,
        }
        tag = revise.record(dest, "pool", pool, verify)
        return ids.read(dest / "pool.json", tag)
