"""Nominate RHS graphs by fitting integral identities before whole-event rollout."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain

import numpy as np

from .construct import Evidence
from .flow_terms import POLICY, Atom, Design, base, design
from .search import Problem, search
from .topology import Graph


def _increment(x: np.ndarray, y: np.ndarray, selected: list[int]) -> np.ndarray:
    """Partial-regression gains from one extra drive after fitting selected ones."""
    if selected:
        q, _ = np.linalg.qr(x[:, selected], mode="reduced")
        x = x - q @ (q.T @ x)
        y = y - q @ (q.T @ y)
    norm = np.sum(x * x, axis=0)
    value = (y @ x) ** 2
    return np.divide(value, norm, out=np.zeros_like(value), where=norm > 1.0e-12)


def nominate(d: Design, y: str) -> tuple[list[int], dict]:
    """Cover simple pathways and distinct drivers before filling the width."""
    magnitude = np.linalg.norm(d.x, axis=0)
    viable = np.flatnonzero(magnitude > 1.0e-12)
    if not len(viable):
        return [], {"greedy": []}
    cols = d.x[:, viable] / magnitude[viable]
    atoms = [d.atoms[j] for j in viable]
    initial = []
    for a in (Atom("one"), Atom("linear", (y,))):
        if a in atoms:
            j = atoms.index(a)
            if _increment(cols, cols[:, j], initial)[j] > 1.0e-10:
                initial.append(j)
    projections = []
    gains = []
    for starting in (initial, []):
        picked = list(starting)
        used = {atoms[j] for j in picked}
        for _ in range(POLICY["max_terms"]):
            value = _increment(cols, d.delta, picked)
            order = np.argsort(-value, kind="stable").tolist()
            projections.append(order)
            k = next((j for j in order if atoms[j] not in used), None)
            if k is None or value[k] <= 1.0e-14 * max(d.delta @ d.delta, 1.0e-30):
                break
            used.add(atoms[k])
            gains.append((k, float(value[k])))
            picked.append(k)
    reserve = []
    all_names = set()
    for idx in projections[0]:
        t = atoms[idx]
        if (
            t.names
            and y not in t.names
            and t.transform == "linear"
            and (
                (t.state == "identity" and not t.modulated)
                or (t.state == "lag" and not t.modulated)
            )
        ):
            reserve.append(idx)
            all_names.add(t.names)

    # A grid here supplies seeds, never a categorical label for a rate.
    def interleave(ranked):
        return chain.from_iterable(zip(*ranked, strict=True))

    forced = {}
    priority = initial + reserve + [k for k, _ in gains]
    for idx in chain(priority, interleave(projections)):
        t = atoms[idx]
        if t not in forced:
            forced[t] = int(viable[idx])
    picked = list(forced.values())[: POLICY["width"]]
    return picked, {
        "greedy": [{"op": atoms[k].key(), "gain": v} for k, v in gains],
        "eligible_operators": len(forced),
        "driver_count": len(all_names),
    }


def graph(equations: list[dict]) -> Graph:
    """A target is itself a dynamic state. A hidden path needs a distinct state."""
    out = Graph()
    for eq in equations:
        y = eq["output"]
        out |= base(y)
        for i, op in enumerate(eq["terms"]):
            out |= Atom.parse(op["atom"]).edit(y, i).graph
    return out


@dataclass(frozen=True)
class LocalFit:
    """Stable gains from a normalized design. Gram scores are nomination only."""

    x: np.ndarray
    norms: np.ndarray
    gram: np.ndarray
    rhs: np.ndarray
    total: float

    @classmethod
    def build(cls, d: Design, candidates: list[int]):
        x = d.x[:, candidates]
        norms = np.linalg.norm(x, axis=0)
        normed = x / norms
        return cls(
            normed,
            norms,
            normed.T @ normed,
            normed.T @ d.delta,
            float(max(1.0e-30, d.delta @ d.delta)),
        )

    def fit(self, subset: tuple[int, ...]) -> tuple[float, list[float]] | None:
        idx = list(subset)
        if not idx:
            return 1.0, []
        cross = self.gram[np.ix_(idx, idx)]
        e = self.rhs[idx]
        try:
            L = np.linalg.cholesky(cross)
            if np.min(np.diag(L)) < 1.0e-5:
                return None
            coef = np.linalg.solve(L.T, np.linalg.solve(L, e))
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(coef).all() or np.any(
            np.abs(coef) < POLICY["min_active"] * np.sqrt(self.total)
        ):
            return None
        rss = max(0.0, float(1 - e @ coef / self.total))
        return rss, (coef / self.norms[idx]).tolist()


def local(d: Design, y: str, cuts: Evidence, prior: Graph) -> tuple[list[dict], dict]:
    """Exact structural search in a nominated menu with a local fit screen."""
    chosen, why = nominate(d, y)
    atoms = [d.atoms[i] for i in chosen]
    edits = tuple(t.edit(y, i) for i, t in enumerate(atoms))
    required, banned, stats = cuts.per_target(y)
    problem = Problem(prior | base(y), edits, required, banned, stats)
    score = LocalFit.build(d, chosen)
    entries = []

    def keep(idx):
        outcome = score.fit(idx)
        if outcome is None:
            return False
        rss, gains = outcome
        cost = problem.cost(idx)
        entries.append((cost, rss, idx, gains))
        # This tolerance concerns the local integral screen, never final accuracy.
        return rss <= 1.0e-5

    result = search(
        problem,
        keep=1,
        budget=POLICY["max_cost"],
        nodes=POLICY["max_work"],
        accept=keep,
        can_complete=lambda idx, rest: len(idx) <= POLICY["max_terms"],
    )

    def equation(candidate):
        cost, loss, idx, gains = candidate
        return {
            "output": y,
            "cost": cost,
            "local_error": loss,
            "terms": [
                {"atom": atoms[j].key(), "gain": g, "seed": list(d.seeds[chosen[j]])}
                for j, g in zip(idx, gains, strict=True)
            ],
        }

    # Keep simple competitive supports as well as a few stronger local fits.
    # A rejection by the local screen is never a proof about another equation.
    candidates = []
    levels = {}
    for item in sorted(entries):
        if item[0] not in levels:
            levels[item[0]] = item
    minimum = min((r[1] for r in entries), default=1.0)
    best = 1.0e100
    for item in levels.values():
        if item[1] < best:
            if item[1] <= max(0.075, 8 * minimum):
                candidates.append(item)
            best = item[1]

    def utility(row):
        return np.log(row[1] + 1.0e-6) + 0.18 * row[0]

    if entries:
        candidates.insert(0, min(entries, key=utility))
    candidates.extend(sorted(entries, key=utility)[: POLICY["shortlist"]])
    unique = {}
    for item in candidates:
        unique.setdefault(item[2], item)
    picks = [equation(row) for row in list(unique.values())[: POLICY["shortlist"]]]
    return picks, {
        "columns": len(d.atoms),
        "nominated": len(chosen),
        "candidates": len(entries),
        "work": result.work,
        "status": result.status,
        "lower": result.frontier,
        "best_per_cost": [equation(x) for x in levels.values()],
        "menu": [{"atom": d.atoms[k].key(), "seed": d.seeds[k]} for k in chosen],
        **why,
    }


def proposals(rows: list, c: dict, info: dict, cuts: Evidence, rule: str) -> dict:
    """Compose nominated local equations. Recheck every full graph jointly."""
    records = {}
    pools = []
    optimistic = Graph()
    for y in c["targets"]:
        d = design(rows, c, info, y, rule)
        # An upstream union is an admissible optimistic relaxation for paths
        # but not for prohibitions. Use a relaxed ban list until full assembly.
        bans = frozenset(
            f
            for f in cuts.forbidden
            if f.source
            not in {u.source for u in optimistic.support(frozenset(c["targets"]))}
        )
        relaxed = Evidence(cuts.required, bans, cuts.statistical, cuts.report)
        picks, record = local(d, y, relaxed, optimistic)
        records[y] = record
        pools.append(picks)
        for eq in picks:
            optimistic |= graph([eq])
    problem = Problem(Graph(), (), cuts.required, cuts.forbidden, cuts.statistical)
    beam = [([], 0.0)]
    width = 4 * POLICY["shortlist"]
    for variants in pools:
        expanded = []
        for prior, old in beam:
            for rank, eq in enumerate(variants):
                value = old + float(
                    np.log(eq["local_error"] + 1.0e-6) + 0.18 * eq["cost"]
                )
                expanded.append(([*prior, eq], value, rank))
        # Protect one representative of each latest hypothesis.
        ordered = sorted(expanded, key=lambda x: x[1])
        reserved = {}
        for item in ordered:
            reserved.setdefault(item[2], item)
        keep = list(reserved.values())
        keep.extend(x for x in ordered if x not in keep)
        beam = [(eq, value) for eq, value, _ in keep[:width]]
    admissible = [
        {"equations": eq, "rule": rule, "local": s, "cost": sum(t["cost"] for t in eq)}
        for eq, s in beam
        if problem.eligible(graph(eq))
    ]
    return {
        "models": admissible,
        "passes": records,
        "rule": rule,
        "joint_rejected": len(beam) - len(admissible),
    }
