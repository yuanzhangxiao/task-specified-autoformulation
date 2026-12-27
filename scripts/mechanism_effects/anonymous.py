"""Post-study quality check for dependence on channel names and column order.

This starts at the bound equations and derivative sign domains. It does not
repeat upstream reading, model construction or fitting. The reference traces
are used only when comparing the results of an independently reordered run.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import casadi as ca
import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import (
    cohort,
    directions,
    measure,
    partition,
    routes,
    stability,
    traces,
    variations,
)
from .system import System


def reorder(s: System, domain: directions.Bounds | None):
    """Rename every channel and reverse all coordinates within each dynamic role."""
    hidden = domain.hidden if domain else ()
    labels = (*s.y, *s.u, *hidden)
    if len(set(labels)) != len(labels):
        raise ValueError("Aliased roles")
    names = {t: f"column_{j:04d}" for j, t in enumerate(labels)}

    def renamed(v):
        return tuple(names[t] for t in reversed(v))

    def order(n, k):
        return list(reversed(range(k))) + list(reversed(range(k, n)))

    ix = order(s.x.numel(), s.measured)
    iu = order(s.signals.numel(), len(s.u))
    x = ca.SX.sym("v", len(ix))
    u = ca.SX.sym("w", len(iu))

    def move(eq):
        # Both within-role permutations are their own inverses.
        return ca.substitute(eq, ca.vertcat(s.x, s.signals), ca.vertcat(x[ix], u[iu]))

    alt = replace(
        s,
        x=x,
        signals=u,
        y=renamed(s.y),
        u=renamed(s.u),
        rhs=move(s.rhs[ix]),
        observation=None
        if s.observation is None
        else move(s.observation[order(len(s.y), 0)]),
        start=s.start[ix],
        left=s.left[iu],
        right=s.right[iu],
    )
    mapped = (
        None
        if domain is None
        else directions.Bounds(
            {(names[t], names[q]): v for (t, q), v in domain.slopes.items()},
            renamed(hidden),
            {names[t]: v for t, v in domain.domain.items()},
        )
    )
    return alt, mapped, names


def check(s, domain, original, split, reference):
    """Compare every certificate, and the full first variations when available."""
    alt, region, names = reorder(s, domain)
    results = directions.algebraic_tests(alt)
    wires = routes.certify(alt, routes.lift(alt), region) if alt.measured else {}
    tested = paths = 0
    mismatches = 0
    seen = set()
    for row in original["pairs"]:
        key = names[row["source"]], names[row["target"]]
        proof = measure._certificate(results, *key, region)
        seen.add(key)
        mismatches += int(proof != row["certificate"])
        tested += 1
    if tested != len(results) or seen != results.keys():
        raise ValueError("Incomplete effect record")
    for row in split.get("rows", []):
        key = names[row["source"]], names[row["target"]]
        mismatches += int(wires.pop(key) != row["certificates"])
        paths += 1
    if wires:
        raise ValueError("Incomplete path record")
    error = 0.0
    curves = 0
    if reference is not None:
        batch = variations.integrate(alt, original["steps"])
        changed = traces.summarize(alt, batch)
        if changed["sizes"] != reference["sizes"]:
            raise ValueError("Inconsistent event grid")
        index = {(r["source"], r["target"]): r["series"] for r in changed["rows"]}
        for r in reference["rows"]:
            data = index.pop((names[r["source"]], names[r["target"]]))
            if data.keys() != r["series"].keys():
                raise ValueError("Inconsistent source roles")
            for field, v in data.items():
                diff = float(
                    measure.changes(np.asarray(v), np.asarray(r["series"][field]))
                )
                if not np.isfinite(diff):
                    raise ArithmeticError("Nonfinite comparison")
                error = max(error, diff)
            curves += 1
        if index:
            raise ValueError("Incomplete review trace")
    return {
        "pairs": tested,
        "routes": paths,
        "mismatches": mismatches,
        "traces": curves,
        "max_discrepancy": error,
        "permuted": max(s.z, len(s.y), len(s.u)) > 1,
    }


def run(base: Path, archive: Path, folder: Path, *, verify=False):
    pins = ids.sha(Path(__file__).with_name("review.json"))
    params = json.loads(Path(__file__).with_name("review.json").read_bytes())
    roster = cohort.load(base, archive)
    main = cohort.read(folder / "study", params["all"], roster)
    parts = partition.load(folder / "routes", params["all"], params["paths"], roster)
    exact = stability.read(
        folder / "stability", params["paths"], params["precise"], parts
    )
    panel = ids.read(folder / "traces" / "manifest.json", params["traces"])["tasks"]
    tasks = {}
    dest = folder / "anonymous"
    with _lock(dest):
        method = ids.write(
            dest / "method.json", {"pins": pins, "source": ids.sha(Path(__file__))}
        )[ids.DIGEST]
        for k, g in sorted(roster.items(), reverse=verify):
            tasks[k] = {}
            for slot in sorted(main[k], reverse=verify):

                def compute(slot=slot, g=g, k=k):
                    s, domain, _ = g.build(slot)
                    ref = None
                    if slot in g.labels:
                        ref = traces.item(folder / "traces", panel[k][slot])["trace"]
                    return check(
                        s,
                        domain,
                        main[k][slot],
                        exact.get((k, slot), parts[k][slot]),
                        ref,
                    )

                r = cohort.receipt(
                    dest / "items",
                    {"method": method, "case": k, "slot": slot},
                    compute,
                    verify=verify,
                )
                tasks[k][slot] = r["computed"]
            print(k, len(tasks[k]), flush=True)
        return ids.write(dest / "manifest.json", {"method": method, "tasks": tasks})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "folder"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    report = run(args.base, args.archive, args.folder, verify=args.verify)
    rows = [r for g in report["tasks"].values() for r in g.values()]
    print(
        {
            k: sum(x[k] for x in rows)
            for k in ("pairs", "routes", "mismatches", "traces", "permuted")
        }
    )
    print("maximum scaled error", max(r["max_discrepancy"] for r in rows))
    print(report[ids.DIGEST])
    if any(r["mismatches"] or r["max_discrepancy"] > measure.MESH for r in rows):
        raise SystemExit(1)
