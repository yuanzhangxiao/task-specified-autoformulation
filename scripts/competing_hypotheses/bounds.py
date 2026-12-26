"""Post hoc intersection with the earlier coefficient-free trajectory checks.

Compute error breakpoints, never an estimated observation error. Keep
evidence for necessary graph properties separate from physical interpretation.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import freeze
from scripts.graph_release import contrasts, locks
from scripts.ordered_assessment.storage import export
from scripts.pathway_assessment import crossing, specification
from scripts.pathway_assessment.public import public_code

from . import generation, grammar, public

Witness = contrasts.Witness | crossing.Crossing


def margin(w: Witness) -> float:
    """Round each bound downward. A strict smaller error would force the clause."""
    if isinstance(w, contrasts.Witness):
        x, y = map(Fraction, w.values)
        gap = float(abs(x - y) / 2)
    else:
        gap = w.radius
    return float(np.nextafter(gap, 0.0))


def thresholds(rows: list[dict], targets: list[str]) -> dict[str, float]:
    """Per-output observed ranges are just units for a joint maximum error."""
    units = {}
    for k in targets:
        x = np.asarray([r["targets"][k] for r in rows], float)
        if not np.isfinite(x).all():
            raise ValueError("Need finite observations")
        scale = float(np.ptp(x))
        if not np.isfinite(scale):
            raise ValueError("Nonfinite range")
        units[k] = float(np.nextafter(scale, np.inf)) if scale else 1.0
    return units


def certificate(
    h: generation.Hypothesis,
    required: Sequence[Witness],
    units: dict[str, float],
) -> dict:
    """A conservative floor, even granting arbitrary dependence on starts.

    Ignore a whole witness if its disjunction permits a start difference.
    The graph stores only some of the implicit start offsets of the fitted laws.
    Empty clauses are reported separately as an assumption check.
    """
    support = h.graph.support(frozenset(units))
    failed = {}
    for i, w in enumerate(required):
        if (
            not w.clause
            or support & w.clause
            or any(f.kind == "initial" for f in w.clause)
        ):
            continue
        candidate = margin(w)
        if candidate > failed.get(w.target, {}).get("error", 0):
            failed[w.target] = {"error": candidate, "witness": i}
    fraction = max(
        (float(np.nextafter(r["error"] / units[y], 0.0)) for y, r in failed.items()),
        default=0.0,
    )
    return {"fraction": fraction, "per_target": failed}


def frontier(p: grammar.Program, rows: list[dict]) -> dict:
    """Report both directions over all patterns. A zero floor proves no feasibility."""
    targets = p.task.names("targets")
    zero = dict.fromkeys(targets, 0.0)
    hits = (*contrasts.bounded(rows, zero), *crossing.bounded(rows, zero))
    matches = [w for w in hits if w.clause]
    conflict = [w for w in hits if not w.clause]
    units = thresholds(rows, targets)
    precondition = max((margin(w) / units[w.target] for w in conflict), default=0.0)
    evidence = specification.implications(p.requirements, matches)
    results = {}
    for r in p.requirements:
        e = evidence["components"][r.key]
        ids = e["graph_witnesses"]
        largest = {}
        for i in ids:
            w = matches[i]
            largest[w.target] = max(largest.get(w.target, 0.0), margin(w))
        results[r.key] = {
            "witnesses": ids,
            "necessary_only": r.extra_semantics,
            "largest_absolute": largest,
            "if_below_margin": e["decision"],
        }
    bounds = {h.key: certificate(h, matches, units) for h in p.bank}

    def floor(bank):
        if not bank:
            return None
        lower = min(bounds[h.key]["fraction"] for h in bank)
        return {
            "fraction": lower,
            "number": len(bank),
            "zero_floor": sum(bounds[h.key]["fraction"] == 0 for h in bank),
            "example": next(h.key for h in bank if bounds[h.key]["fraction"] == lower),
        }

    panels = {}
    for arm, bank in (
        ("deletion", [h for h in p.bank if h.base]),
        ("expanded", p.bank),
    ):
        records = {}
        for k in [r.key for r in p.requirements] + ["entire"]:
            violating = [
                h for h in bank if (bool(h.fails) if k == "entire" else k in h.fails)
            ]
            satisfying = [
                h for h in bank if (not h.fails if k == "entire" else k not in h.fails)
            ]
            records[k] = {
                "satisfying": floor(satisfying),
                "violating": floor(violating),
                "only_violates_this": floor([h for h in violating if len(h.fails) == 1])
                if k != "entire"
                else None,
            }
        panels[arm] = records
    return {
        "ranges": units,
        "assumption_floor": precondition,
        "incompatible_pairs": [w.report() for w in conflict],
        "witnesses": [w.report() for w in matches],
        "requirements": results,
        "panels": panels,
        "limits": bounds,
    }


def run(compiled: Path, method: Path, pin: str, root: Path) -> dict:
    version = freeze.load(method, pin)
    local = (
        *tuple(
            "competing_hypotheses/" + n
            for n in ("__init__", "generation", "lag", "grammar", "public", "bounds")
        ),
        "graph_release/topology",
        "graph_release/contrasts",
        "graph_release/causal_assess",
        "pathway_assessment/specification",
        "pathway_assessment/crossing",
        "pathway_assessment/public",
    )
    cfg = {"method": pin, "name": "rival_structural_floors_v1"}
    with _lock(root):
        seal = locks.pin(root, cfg, public_code(local))
        tasks = {}
        for i, (k, item) in enumerate(sorted(version["tasks"].items())):
            task, rows = public.packet(compiled, k, item)
            tasks[k] = locks.stage(
                root,
                f"cuts_{i:03d}",
                seal,
                partial(frontier, grammar.compile_program(task), rows),
            )
        digest = export(
            root / "results.json", {"plan": seal, "config": cfg, "tasks": tasks}
        )
        return {"plan": seal, "digest": digest, "tasks": len(tasks)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compiled", type=Path)
    p.add_argument("method", type=Path)
    p.add_argument("pin")
    p.add_argument("root", type=Path)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
