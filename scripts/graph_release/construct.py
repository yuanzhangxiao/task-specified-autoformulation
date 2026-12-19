"""Construct minimum-cost adequate equations over a declared finite grammar.

A deployment budget constrains the vocabulary, graph work and number of gains.
The certificate applies only inside that box and conditional on upstream fits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from . import basis, evidence
from .contrasts import bounded, irredundant
from .search import Problem, search
from .topology import Clause, Fact, Graph

POLICY = {
    "version": "portable-graph-1",
    "width": 28,
    "cost": 7,
    "nodes": 12000,
    "terms": 3,
    "stride": 8,
    "verify": 16,
    "agreement": 0.002,
    "goal": 0.01,
    "max_event": 0.05,
    "alpha": 0.025,
    "fit_tail": 0.01,
    "condition": 1.0e8,
    "min_relative_gain": 1.0e-10,
    "alternatives": 3,
}


@dataclass(frozen=True)
class Evidence:
    required: tuple[Clause, ...]
    forbidden: frozenset[Fact]
    statistical: evidence.Screen | None
    report: dict

    def per_target(self, y: str) -> tuple:
        requirements = tuple(
            c for c in self.required if not c or all(f.target == y for f in c)
        )
        exclusions = frozenset(x for x in self.forbidden if x.target == y)
        test = self.statistical
        if test is not None:
            # Retain original critical values across all output-specific subproblems.
            keep = [
                i
                for i, c in enumerate(test.clauses)
                if not c or all(f.target == y for f in c)
            ]
            test = evidence.Screen(
                tuple(test.clauses[i] for i in keep),
                test.charge[keep, :],
                test.contrasts,
                test.alpha,
            )
        return requirements, exclusions, test


def compile_evidence(c: dict, rows: list[dict]) -> Evidence:
    """Use the supplied observation contract. Unknown error gives no hard data cut."""
    required = tuple(frozenset(Fact(*v) for v in clause) for clause in c["required"])
    forbidden = frozenset(Fact(*f) for f in c["excluded"])
    sd, errors = c["independent_gaussian_sd"], c["error_bounds"]
    diagnostic = {"public_clauses": [sorted(s) for s in required]}
    test = None
    if sd:
        test = evidence.screen(rows, sd, alpha=POLICY["alpha"])
        diagnostic.update(
            assumption="independent Gaussian measurement noise",
            contrasts=test.contrasts,
            alpha=test.alpha,
            individual=[sorted(x) for x in test.individual()],
        )
    elif errors:
        witnesses = bounded(rows, errors)
        required += tuple(w.clause for w in witnesses)
        diagnostic.update(
            assumption="bounded errors", proofs=[p.report() for p in witnesses]
        )
    else:
        diagnostic.update(
            assumption="unspecified errors", scope="descriptive loss only"
        )
    # An ordinary path prohibition also rules out any stronger dynamic path.
    # Work in an optimistic superset, so only contradictions trigger a verdict.
    all_clauses = required + (() if test is None else test.clauses)
    possible = frozenset(
        f
        for clause in all_clauses
        for f in clause
        if f not in forbidden
        and (f.kind == "initial" or Fact(f.source, f.target) not in forbidden)
    )
    blocked = [sorted(s) for s in required if not possible & s]
    if blocked:
        diagnostic.update(impossible=blocked)
    elif test is not None and (cut := test.obstruction(possible)) is not None:
        diagnostic.update(excluded=sorted(cut))
    return Evidence(irredundant(required), forbidden, test, diagnostic)


@dataclass(frozen=True)
class Outcome:
    initial: np.ndarray
    change: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray
    scale: float
    limit: float
    worst: float | None
    bound: float | None
    domain: str

    def scores(self, error: np.ndarray) -> tuple[float, float]:
        losses = np.add.reduceat((error / self.scale) ** 2, self.starts) / self.sizes
        return float(losses.mean()), float(losses.max())


def outcome(c, rows, y) -> Outcome:
    """Normalize loss per event. A known noise law sets a joint lack-of-fit limit."""
    cols = [np.array(r["targets"][y], float) for r in rows]
    sizes = np.array([len(a) - 1 for a in cols])
    starts = np.cumsum(np.r_[0, sizes[:-1]])
    initial = np.repeat([a[0] for a in cols], sizes)
    post = np.concatenate([a[1:] for a in cols])
    scale = max(
        float(np.std(np.concatenate(cols))), 1.0e-10 * max(1.0, abs(post).max())
    )
    limit = POLICY["goal"] * len(post) * scale**2
    worst = POLICY["max_event"]
    bound = c["error_bounds"].get(y)
    if c["independent_gaussian_sd"]:
        sd = c["independent_gaussian_sd"][y]
        limit = float(
            sd**2 * chi2.isf(POLICY["fit_tail"] / len(c["targets"]), len(post))
        )
        worst = None
    elif bound is not None:
        limit = len(post) * bound**2
        worst = None
    return Outcome(
        initial,
        post - initial,
        starts,
        sizes,
        scale,
        limit,
        worst,
        bound,
        c["domains"].get(y, "unrestricted"),
    )


def active(terms: list[basis.Term], gains: list[float]) -> bool:
    """Prevent a linear term and a same-pole difference from hiding cancellation."""
    by_slot = {}
    for t, g in zip(terms, gains, strict=True):
        if not np.isfinite(g) or g == 0.0:
            return False
        if t.shape in ("linear", "difference", "start"):
            a = by_slot.setdefault((t.sources, t.rate), [[], []])
            if t.shape != "start":
                a[0].append(g)
            if t.shape != "linear":
                a[1].append(g if t.shape == "start" else -g)
    for pair in by_slot.values():
        for values in pair:
            if values and abs(sum(values)) <= (
                POLICY["min_relative_gain"] * sum(map(abs, values))
            ):
                return False
    return True


def _residual(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    if X.shape[1] == 0:
        return y
    q, _ = np.linalg.qr(X, mode="reduced")
    return y - q @ (q.T @ y)


def _nominate(
    x: np.ndarray, response: np.ndarray, terms: tuple[basis.Term, ...], width: int
) -> tuple[list[int], dict]:
    """Nominate by nested least squares. This is a heuristic, not an exclusion."""
    scales = np.linalg.norm(x, axis=0)
    known = {}
    viable = []
    for j, t in enumerate(terms):
        if scales[j] <= 1e-14:
            continue
        # Keep alias mechanisms from different source channels. Remove duplicate
        # change-vs-level columns only when they coincide by construction.
        if (
            t.shape == "difference"
            and (t.sources, t.rate) in known
            and np.array_equal(x[:, known[t.sources, t.rate]], x[:, j])
        ):
            continue
        if t.shape == "linear":
            known[t.sources, t.rate] = j
        viable.append(j)
    z = x[:, viable] / scales[viable]
    total = float(response @ response)
    picks = []
    improvements = []
    trace = []
    for _ in range(POLICY["terms"]):
        block = z[:, picks]
        r = _residual(block, response)
        remaining = _residual(block, z)
        energy = np.sum(remaining * remaining, axis=0)
        value = np.divide(
            (r @ remaining) ** 2,
            energy,
            out=np.zeros(len(energy)),
            where=energy > 1e-15,
        )
        order = np.argsort(-value, kind="stable").tolist()
        trace.append(order)
        if not order or value[order[0]] <= 1.0e-20 * max(total, 1.0e-30):
            break
        picks.append(order[0])
        improvements.append(float(value[order[0]]))
    # Reserve the best representative per available source, then interleave
    # the residual rankings so strongly excited signals cannot take all slots.
    priority = picks.copy()
    covered = set()
    for k in trace[0]:
        t = terms[viable[k]]
        if t.shape == "linear" and t.sources not in covered:
            priority.append(k)
            covered.add(t.sources)
    priority.extend(j for group in zip(*trace, strict=True) for j in group)
    selected = list(dict.fromkeys(viable[k] for k in priority))[:width]
    return selected, {
        "available": len(viable),
        "nominated": len(selected),
        "greedy": [terms[viable[k]].key() for k in picks],
        "rss_reductions": improvements,
    }


def _fit(x: np.ndarray, data: Outcome, selected: tuple[int, ...]) -> tuple | None:
    """Fit every selected gain jointly. Reject degenerate or inactive terms."""
    block = x[:, selected]
    scale = np.linalg.norm(block, axis=0)
    if np.any(scale == 0.0):
        return None
    gains, _, _, s = np.linalg.lstsq(block / scale, data.change, rcond=None)
    if len(selected) and (
        len(s) < len(selected)
        or s[0] > s[-1] * POLICY["condition"]
        or np.min(np.abs(gains)) < POLICY["min_relative_gain"] * data.scale
    ):
        return None
    gains = gains / scale
    delta = block @ gains
    diff = data.change - delta
    mean, worst = data.scores(diff)
    possible = data.initial + delta
    if (data.domain == "positive" and possible.min() <= 0.0) or (
        data.domain == "nonnegative" and possible.min() < -1.0e-10
    ):
        return None
    accepted = (
        float(diff @ diff) <= data.limit
        and (data.worst is None or worst <= data.worst)
        and (data.bound is None or float(np.max(np.abs(diff))) <= data.bound)
    )
    return accepted, mean, worst, gains.tolist()


def full_graph(equations: list[dict]) -> Graph:
    result = Graph()
    for eq in equations:
        y = eq["output"]
        result |= basis.base(y)
        for key in eq["terms"]:
            result |= basis.Term.parse(key).edit(y).graph
    return result


def _pass(
    c: dict,
    rows: list[dict],
    y: str,
    info: dict,
    previous: list[dict],
    cuts: Evidence,
    data: Outcome,
    expanded: bool,
) -> tuple[list[dict], dict]:
    library = basis.vocabulary(c, info, y, expanded=expanded)
    z = basis.features(rows, c, info, library, previous, POLICY["stride"])
    chosen, nomination = _nominate(z, data.change, library, POLICY["width"])
    terms = [library[i] for i in chosen]
    x = z[:, chosen]
    req, bans, stats = cuts.per_target(y)
    base = full_graph(previous) | basis.base(y)
    problem = Problem(base, tuple(t.edit(y) for t in terms), req, bans, stats)
    feasible = {}
    closest = None
    diagnostics = {
        "span_pruned": 0,
        "size_pruned": 0,
        "inactive_or_domain": 0,
        "fits": 0,
    }
    noise_margin = 1e-10 * (float(data.change @ data.change) + data.scale**2)

    def promising(picked, pending):
        if len(picked) > POLICY["terms"]:
            diagnostics["size_pruned"] += 1
            return False
        if len(picked) == POLICY["terms"]:
            pending = ()
        if not picked or not pending or len(pending) <= 3:
            block = x[:, picked + pending]
            residual = _residual(block, data.change)
            if float(residual @ residual) > data.limit + noise_margin:
                diagnostics["span_pruned"] += 1
                return False
        return True

    def keep(picked):
        nonlocal closest
        diagnostics["fits"] += 1
        result = _fit(x, data, picked)
        if result is None:
            diagnostics["inactive_or_domain"] += 1
            return False
        ok, loss, worst, gains = result
        if not active([terms[i] for i in picked], gains):
            diagnostics["inactive_or_domain"] += 1
            return False
        equation = {
            "output": y,
            "terms": [terms[i].key() for i in picked],
            "gains": gains,
            "cost": problem.cost(picked),
            "mean_nmse": loss,
            "worst_nmse": worst,
        }
        if closest is None or loss < closest["mean_nmse"]:
            closest = equation
        if ok:
            feasible[picked] = equation
        return ok

    cert = search(
        problem,
        keep=1,
        nodes=POLICY["nodes"],
        budget=POLICY["cost"],
        can_complete=promising,
        accept=keep,
    )
    ranked = sorted(
        feasible.values(),
        key=lambda row: (
            row["cost"],
            row["mean_nmse"],
            row["worst_nmse"],
            row["terms"],
        ),
    )
    if ranked and ranked[0]["cost"] != cert.solutions[0].cost:
        raise ArithmeticError("Disagreement about minimum cost")
    stats = {
        "expanded_vocabulary": expanded,
        "nominations": nomination,
        "menu": [t.key() for t in terms],
        "status": cert.status,
        "frontier": cert.frontier,
        "eligible": len(ranked),
        "work": cert.work | diagnostics,
        "best_evaluated": closest,
        "rss_limit": float(data.limit),
        "training_scale": float(data.scale),
    }
    return ranked, stats


def construct(c: dict, rows: list[dict]) -> dict:
    """Trigger extension only after the simpler vocabulary has no accepted support."""
    info = basis.settings(rows, c)
    constraints = compile_evidence(c, rows)
    issue = {
        "contract": c,
        "settings": info,
        "evidence": constraints.report,
        "passes": {},
    }
    if "impossible" in constraints.report or "excluded" in constraints.report:
        return issue | {
            "reason": (
                "logical conflict under stated assumptions"
                if "impossible" in constraints.report
                else "statistical conflict under specified noise"
            ),
            "models": [],
        }
    equations = []
    alternates = []
    for y in c["targets"]:
        data = outcome(c, rows, y)
        attempts = []
        issue["passes"][y] = attempts
        for expanded in (False, True):
            ranked, record = _pass(
                c, rows, y, info, equations, constraints, data, expanded
            )
            attempts.append(record)
            if ranked:
                break
        if not ranked:
            return issue | {
                "reason": "no adequate equation within the budget",
                "models": [],
            }
        if y == c["targets"][-1]:
            alternates = [
                [*equations, other]
                for other in ranked[1:]
                if other["cost"] == ranked[0]["cost"]
            ][: POLICY["alternatives"] - 1]
        equations.append(ranked[0])
    problem = Problem(
        Graph(),
        (),
        constraints.required,
        constraints.forbidden,
        constraints.statistical,
    )
    final = [
        eqs for eqs in [equations, *alternates] if problem.eligible(full_graph(eqs))
    ]
    return issue | {
        "reason": "screened" if final else "joint transmission conflict",
        "models": final,
    }
