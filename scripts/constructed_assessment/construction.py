"""Hold out the queried requirement, search complete graphs and retain rivals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import comb, log

import numpy as np

from scripts.graph_release import basis, construct, portable, search
from scripts.ordered_assessment import bank

from . import models
from .task import Task, features, library, nominate


@dataclass(frozen=True)
class Option:
    cost: int
    picks: tuple[int, ...]
    score: float
    diagnostic: dict


def _active(terms: list[basis.Term], x, data, picks: tuple[int, ...]):
    trial = construct._fit(x, data, picks)
    if trial is None or not construct.active([terms[i] for i in picks], trial[3]):
        return None
    ok, nmse, worst, gains = trial
    return {"rss_ok": bool(ok), "nmse": nmse, "worst": worst, "ls_gains": gains}


def _prior_cost(size: int, width: int, cost: int) -> float:
    return log(comb(width, size)) + cost * log(2)


def _search(
    task: Task,
    terms: list[basis.Term],
    x: np.ndarray,
    cfg: dict,
    cuts: construct.Evidence,
) -> tuple[dict[str, list[Option]], dict]:
    """Apply every independent hard clause. A poor rival may still inform a test."""
    y = task.target
    data = construct.outcome(task.rule, task.rows, y)
    required, forbidden, screen = cuts.per_target(y)
    problem = search.Problem(
        basis.base(y), tuple(t.edit(y) for t in terms), required, forbidden
    )
    count = sum(comb(len(terms), k) for k in range(cfg["terms"] + 1))
    cert = search.search(
        problem,
        keep=count,
        nodes=cfg["nodes"],
        budget=cfg["cost"],
        can_complete=lambda picks, pending: len(picks) <= cfg["terms"],
    )
    buckets = {c: [] for c in bank.CLASSES}
    fit = task.a
    diagnostics = Counter()
    for solution in cert.solutions:
        indices, cost = solution.picked, solution.cost
        diagnostics["considered"] += 1
        check = _active(terms, x, data, indices)
        if check is None:
            diagnostics["degenerate"] += 1
            continue
        g = problem.graph(indices)
        facts = g.support(frozenset({y}))
        c = models.label(facts, task.source, y)
        check["transmission_ok"] = screen is None or screen.obstruction(facts) is None
        diagnostics["rss_ok"] += int(check["rss_ok"])
        diagnostics["transmission_ok"] += int(check["transmission_ok"])
        value = models.regression(
            "trial",
            c,
            facts,
            x[:, indices],
            x[:1, indices],
            fit,
            cfg["prior_sd_units"],
            _prior_cost(len(indices), len(terms), cost),
            check,
        )
        buckets[c].append(Option(cost, indices, value.logweight, check))
    selected = {
        c: sorted(v, key=lambda m: (-m.score, m.cost, m.picks))[
            : cfg["representatives"]
        ]
        for c, v in buckets.items()
    }
    work = {
        "search": cert.status,
        "frontier": cert.frontier,
        "work": cert.work,
        "fit_counts": dict(diagnostics),
        "valid": {c: len(bucket) for c, bucket in buckets.items()},
        "kept": {c: len(group) for c, group in selected.items()},
    }
    return selected, work


def _record(task, terms, x, future, cfg, label, option, name):
    """Attach equations to the exact class-specific predictor used on panel B."""
    use = option.picks
    chosen = [terms[j] for j in use]
    equation = {"output": task.target, "terms": [t.key() for t in chosen]}
    graph = construct.full_graph([equation])
    support = graph.support(frozenset({task.target}))
    if models.label(support, task.source, task.target) != label:
        raise ValueError("Serialized graph contradicts the search")
    fit = models.regression(
        name,
        label,
        support,
        x[:, use],
        future[:, use],
        task.a,
        cfg["prior_sd_units"],
        _prior_cost(len(use), len(terms), option.cost),
        option.diagnostic
        | equation
        | {"cost": option.cost, "modes": len({t.rate for t in chosen if t.rate >= 0})},
    )
    if fit.logweight != option.score:
        raise ValueError("Replaying a shortlisted fit gave a different score")
    gains = (np.array(fit.detail["normalized_gains"]) * task.d.sd).tolist()
    fit.detail.update(
        gains=gains,
        equations=portable.equations(
            {"settings": task.info, "equations": [equation | {"gains": gains}]}
        ),
    )
    return fit


def search_bank(task: Task, cfg: dict, *, expanded: bool, cuts: construct.Evidence):
    """Search only A. B schedules are used after construction to issue predictions."""
    terms = library(task, expanded)
    design = features(task, terms, train=True)
    pick, trace = nominate(task, terms, design, cfg["width"])
    chosen = [terms[i] for i in pick]
    x = design[:, pick]
    best, logbook = _search(task, chosen, x, cfg, cuts)
    future = features(task, tuple(chosen), train=False)
    engine = "graph" if expanded else "linear"
    models_out = tuple(
        _record(task, chosen, x, future, cfg, c, option, f"{engine}_{c}_{j}")
        for c, options in best.items()
        for j, option in enumerate(options)
    )
    return models.normalize(models_out), logbook | {
        "nomination": trace,
        "vocabulary": len(terms),
        "menu": [term.key() for term in chosen],
    }


def dense(task: Task, cfg: dict) -> models.Menu:
    """All columns of this grammar with the same per-gain prior and no nomination."""
    terms = library(task, True)
    x = features(task, terms, train=True)
    future = features(task, terms, train=False)
    y = task.target
    out = []
    for c in bank.CLASSES:
        use = tuple(
            i
            for i, t in enumerate(terms)
            if task.source not in t.sources or c == "H" or (c == "C" and t.rate < 0)
        )
        eq = {"output": y, "terms": [terms[i].key() for i in use]}
        graph = construct.full_graph([eq])
        support = graph.support(frozenset({y}))
        if models.label(support, task.source, y) != c:
            raise ValueError("Unsupported dense restriction")
        out.append(
            models.regression(
                "dense_" + c,
                c,
                support,
                x[:, use],
                future[:, use],
                task.a,
                cfg["prior_sd_units"],
                0.0,
                {"columns": len(use)},
            )
        )
    return models.normalize(tuple(out))
