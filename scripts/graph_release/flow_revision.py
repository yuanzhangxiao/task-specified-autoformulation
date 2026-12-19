"""Residual-driven addition, deletion and replacement of one graph contribution.

Condition on the existing operators (including fitted decay rates), but jointly
re-estimate all gains in the affected equation. Ranking is for nomination only.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy

import numpy as np

from autoformalism.staged_topology import content_hash

from . import flow_search, flow_terms
from .flow_terms import POLICY, Atom, Design
from .search import Problem


def signature(m: dict) -> str:
    rhs = [(e["output"], sorted(t["atom"] for t in e["terms"])) for e in m["equations"]]
    return content_hash([m["rule"], rhs])


def incremental(x: np.ndarray, y: np.ndarray, new: np.ndarray) -> tuple:
    """Exact local RSS reductions for a block of prospective new columns."""
    if x.shape[1]:
        q, r = np.linalg.qr(x, mode="reduced")
        if np.min(np.abs(np.diag(r))) <= 1.0e-10 * np.linalg.norm(x):
            return None
        y = y - q @ (q.T @ y)
        z = new - q @ (q.T @ new)
    else:
        z = new
    energy = np.sum(z * z, axis=0)
    ok = energy > 1.0e-10 * np.maximum(np.sum(new * new, axis=0), 1.0e-25)
    gains = np.divide((y @ z) ** 2, energy, out=np.zeros_like(energy), where=ok)
    return float(y @ y), gains


def _terms(eq: dict) -> list:
    return [(Atom.parse(t["atom"]), tuple(t["seed"])) for t in eq["terms"]]


def _suggest(eq: dict, old: Design, menu: Design) -> Iterator:
    """Retain the best conditional reductions by edit price, including deletion."""
    size = len(old.atoms)
    total = max(float(menu.delta @ menu.delta), 1.0e-30)
    for k in range(size + 1):
        keep = [i for i in range(size) if i != k]
        current = old.x[:, keep]
        remaining = {old.atoms[i] for i in keep}
        score = incremental(current, menu.delta, menu.x)
        if score is None:
            continue
        rss, improvement = score
        if not keep and not size:
            continue
        old_term = None if k == size else old.atoms[k]
        # A full inner search would always evaluate every candidate. Keep one
        # best residual per price, subject to the final joint graph audit.
        group = {}
        if k < size and keep:
            group[0] = (rss / total, None)
        if len(keep) < POLICY["max_terms"]:
            for j in np.argsort(-improvement, kind="stable"):
                if improvement[j] < 1.0e-12 * total:
                    break
                a = menu.atoms[j]
                if a in remaining or a == old_term:
                    continue
                price = a.price + a.depth
                if price not in group:
                    group[price] = (max(0.0, rss - improvement[j]) / total, int(j))
        for ratio, j in group.values():
            atoms = [(old.atoms[i], old.seeds[i]) for i in keep]
            block = current
            if j is not None:
                atoms.append((menu.atoms[j], menu.seeds[j]))
                block = np.column_stack((block, menu.x[:, j]))
            cost = sum(a.price + a.depth for a, _ in atoms)
            if cost > POLICY["max_cost"]:
                continue
            coefs, _, rank, _ = np.linalg.lstsq(block, menu.delta, rcond=1.0e-9)
            if rank < len(atoms) or not np.all(np.isfinite(coefs)):
                continue
            error = menu.delta - block @ coefs
            # All fitting events matter. A short high-error intervention can
            # change the ordering even when it has little total weight.
            event = np.add.reduceat(error**2, menu.starts) / menu.sizes
            worst = float(event.max() * len(error) / total)
            change = {
                "output": eq["output"],
                "terms": [
                    {"atom": a.key(), "gain": float(g), "seed": list(b)}
                    for ((a, b), g) in zip(atoms, coefs, strict=True)
                ],
                "local_error": float(ratio),
                "cost": cost,
            }
            yield (
                change,
                {
                    "removed": None if k == size else old.atoms[k].key(),
                    "added": None if j is None else menu.atoms[j].key(),
                    "worst": worst,
                    "rss_before_addition": rss,
                    "conditional_gain": 0.0 if j is None else float(improvement[j]),
                },
            )


def revisions(trials: list, checker: Problem, rows: list) -> list[dict]:
    """Rank repairs by repeated training evidence and price. No outside events."""
    used = {signature(t["model"]) for t in trials}
    cache = {}
    order = []
    for item in trials:
        m = item["model"]
        if not item["audit"].get("targets"):
            continue
        c, info, rule = m["contract"], m["settings"], m["rule"]
        for i, eq in enumerate(m["equations"]):
            y = eq["output"]
            if not eq["terms"]:
                continue
            if (rule, y) not in cache:
                cache[rule, y] = flow_terms.design(rows, c, info, y, rule)
            old = flow_terms.columns(rows, info, y, rule, _terms(eq))
            other_loss = sum(
                t["mean"] for k, t in item["audit"]["targets"].items() if k != y
            )
            for update, details in _suggest(eq, old, cache[rule, y]):
                joint = deepcopy(m["equations"])
                joint[i] = update
                cost = m["cost"] - eq["cost"] + update["cost"]
                support = {
                    "equations": joint,
                    "cost": cost,
                    "rule": rule,
                    "parent": signature(m),
                    "edit": details | {"output": y},
                }
                if signature(support) in used or not checker.eligible(
                    flow_search.graph(joint)
                ):
                    continue
                # This complexity tradeoff spends a fitting slot only. It
                # cannot approve the proposed graph or override a public rule.
                error = update["local_error"] + 0.1 * details["worst"] + other_loss
                order.append((float(np.log(error + 0.0001) + 0.25 * cost), support))
    out = []
    for _, proposal in sorted(order, key=lambda x: x[0]):
        mark = signature(proposal)
        if mark not in used:
            used.add(mark)
            out.append(proposal)
    return out
