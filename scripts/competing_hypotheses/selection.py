"""Search both structural rosters on a fitting fold. No evaluation target arguments."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from itertools import islice

import numpy as np

from autoformalism.research import formal_task as ft

from . import process, routes
from .generation import Hypothesis, Settings, comparisons
from .grammar import Program
from .numerics import Fold, Prediction

Grid = Callable[[Settings], Iterator[Prediction]]
TIE = 1.0e-10


def solver(f: Fold) -> Grid:
    """Choose a mathematical operator from the required roles only."""
    for m in f.task.mechanisms:
        if isinstance(m, ft.Removal):
            return routes.Removal(f, m).candidates
        if isinstance(m, ft.Balance):
            return process.Balance(f, m).candidates
        if isinstance(m, ft.Storage):
            return process.Storage(f, m).candidates
        if isinstance(m, ft.Feedback):
            return process.Feedback(f, m).candidates
        if not isinstance(m, ft.Path):
            raise ValueError("No numerical operator")
    return partial(routes.responses, f)


@dataclass(frozen=True)
class Fit:
    """A setting in the structural and numerical grid."""

    key: str
    index: int
    error: float
    size: tuple[int, int, int]
    warnings: dict[str, float]

    @property
    def tag(self) -> str:
        return f"{self.key}_{self.index}"


def best(pool: Sequence[Fit]) -> Fit | None:
    """Use simplicity only for ties within a prospective numerical tolerance."""
    if not pool:
        return None
    optimum = min(x.error for x in pool)
    same = (x for x in pool if x.error <= optimum + TIE * max(optimum, 1.0))
    return min(same, key=lambda x: (x.size, x.key, x.index))


def fit(h: Hypothesis, f: Fold, trials: Grid) -> list[Fit]:
    """Use the same grid and fitting data for every comparison. Never clip signs."""
    g = h.graph
    candidates = []
    for i, p in enumerate(trials(h.choice)):
        p.check(f)
        error = p.fit_score(f)
        if not np.isfinite(error):
            raise ArithmeticError("Nonfinite fitting score")
        cost = (len(g.states), len(g.edges) + len(g.initial), len(p.coefficients))
        candidates.append(Fit(h.key, i, error, cost, p.warnings(f, f.fit)))
    if not candidates:
        raise ValueError("Empty rate grid")
    return candidates


def arm(
    program: Program,
    bank: Sequence[Hypothesis],
    by_key: dict[str, list[Fit]],
    *,
    clean: bool,
) -> tuple[dict, set[str]]:
    """Also record the nearest rival to the selected compliant choice in edit count."""
    groups = comparisons(bank, program.requirements)
    selected: set[str] = set()

    def choose(indices):
        pool = [
            a
            for i in indices
            for a in by_key[bank[i].key]
            if not clean or not a.warnings
        ]
        winner = best(pool)
        if winner is not None:
            selected.add(winner.tag)
            return winner.tag
        return None

    parent = choose(groups["entire"]["compliant"])
    forms = {h.key: h.choice for h in bank}
    opposite = {}
    for key, group in groups.items():
        ids = group["rivals"]
        alt = choose(ids)
        info = {k: group[k] for k in ("status", "collateral", "companions")}
        nearest = None
        distance = None
        if ids and parent and alt:
            base = forms[parent.split("_")[0]]
            gaps = {
                i: sum(v != base[u] for u, v in bank[i].choice.items())
                for i in ids
                if not clean or any(not a.warnings for a in by_key[bank[i].key])
            }
            distance = min(gaps.values())
            nearest = choose([i for i, gap in gaps.items() if gap == distance])
        opposite[key] = dict(
            info, rival=alt, alternatives=len(ids), closest=nearest, edits=distance
        )
    return {
        "pool": len(bank),
        "compliant": len(groups["entire"]["compliant"]),
        "parent": parent,
        "against": opposite,
    }, selected


def replay(estimate: Fit, h: Hypothesis, trials: Grid, f: Fold) -> Prediction:
    """Retrieve an exact numerical trial, including the fitted nuisance coefficients."""
    p = next(islice(trials(h.choice), estimate.index, None))
    p.check(f)
    if p.fit_score(f) != estimate.error:
        raise ArithmeticError("Numerical replay mismatch")
    return p


def record(h: Hypothesis, a: Fit, p: Prediction, f: Fold) -> dict:
    return {
        **asdict(a),
        "settings": h.choice,
        "violates": sorted(h.fails),
        "rates": p.rates,
        "rank": p.rank,
        "coefficients": p.coefficients,
        "omitted_warnings": p.warnings(f, ~f.fit),
        "forecast": {s: v[~f.fit, 1:].tolist() for s, v in p.values.items()},
    }


def audit_aliases(
    program: Program,
    estimates: dict[str, list[Fit]],
    prediction: Callable[[str], Prediction],
    parents: set[str],
) -> dict:
    """For the *same* fitted coefficients, challenge the serial attribution.

    Use the same grid setting in both models. The parallel regressor, independently
    checked before any fit, is canonicalized with its serial twin. An exact tie
    holds for every rate and every driver in the declared upstream class.
    """
    roles = [m for m in program.task.mechanisms if isinstance(m, ft.Removal)]
    if not roles:
        return {}
    slots = [x.slot for x in program.axes]

    def key(p):
        return tuple(p[k] for k in slots)

    forms = {h.key: h for h in program.bank}
    by_choice = {key(h.choice): h for h in program.bank}
    audit = {}
    for tag in sorted(parents):
        hh, i = tag.split("_")
        parent = forms[hh]
        if parent.choice["slow"] != "serial" or parent.fails:
            raise ValueError("Expected a compliant serial parent")
        p = prediction(tag)
        audit[tag] = {}
        for name in ["parallel"] if roles[0].measured_rate else ["parallel", "supply"]:
            twin = by_choice[key(parent.choice | {"slow": name})]
            if not twin.fails:
                raise ValueError("Opposing interpretation did not change compliance")
            fit_tag = estimates[twin.key][int(i)].tag
            q = prediction(fit_tag)
            gap = {s: float(abs(v - q.values[s]).max()) for s, v in p.values.items()}
            if any(gap.values()):
                raise ArithmeticError(
                    "Matched equations differ from predicted equivalence"
                )
            audit[tag][name] = {
                "alternative": fit_tag,
                "max_difference": gap,
                "violates": sorted(twin.fails),
            }
    return audit


def select(program: Program, f: Fold) -> dict:
    """Return every selection and its omitted-event predictions before scoring."""
    if f.task != program.task:
        raise ValueError("Changed roles")
    trials = solver(f)
    by_key = {h.key: fit(h, f, trials) for h in program.bank}
    fits = {a.tag: a for v in by_key.values() for a in v}
    forms = {h.key: h for h in program.bank}
    records, parents, tags = {}, set(), set()
    for name, bank in (
        ("deletion", [h for h in program.bank if h.base]),
        ("expanded", program.bank),
    ):
        for clean in (False, True):
            obj, chosen = arm(program, bank, by_key, clean=clean)
            if obj["parent"]:
                parents.add(obj["parent"])
            records[name + ("_domain" if clean else "")] = obj
            tags.update(chosen)
    results: dict[str, Prediction] = {}

    def prediction(tag):
        if tag not in results:
            a = fits[tag]
            results[tag] = replay(a, forms[a.key], trials, f)
        return results[tag]

    for tag in sorted(tags):
        prediction(tag)
    audits = audit_aliases(program, by_key, prediction, parents)
    return {
        "fit": [s for i, s in enumerate(f.events) if f.fit[i]],
        "omitted": [s for i, s in enumerate(f.events) if not f.fit[i]],
        "scales": f.scales,
        "centers": f.centers,
        "constant_on_fit": [s for s, x in f.signals.items() if not np.ptp(x[f.fit])],
        "constant_overall": [s for s, x in f.signals.items() if not np.ptp(x)],
        "trials": len(fits),
        "sign_warnings": sum(bool(a.warnings) for a in fits.values()),
        "arms": records,
        "aliases": audits,
        "selected": {
            tag: record(forms[fits[tag].key], fits[tag], p, f)
            for tag, p in results.items()
        },
        "best_fitting_error": {k: min(a.error for a in v) for k, v in by_key.items()},
    }
