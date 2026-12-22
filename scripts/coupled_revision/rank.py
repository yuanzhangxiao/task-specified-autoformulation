"""Screen bounded outer operations on a trajectory-selected argument pair.

A compressed response surface shortlists settings. Recheck the leaders at
every observed knot before allocating any nonlinear fit. Package choices
without any external target schedules or scientific names.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.open_expansion import formula
from scripts.shape_arguments import operations, policies, screen

from . import operators, placement

TIE_DIGITS = 12
SAME = 1.0 - 1e-8


def _key(t):
    return (
        t["port"],
        tuple(x[0] for x in t["axes"]),
        t["operation"],
        t["template"],
        tuple(t["settings"]),
    )


def _menu(site: placement.Site):
    single = site.axes[0] == site.axes[1]
    for template in screen.TEMPLATES:
        if single and "Y" in template:
            continue
        shape = formula.compile_form(template)
        args = screen._probe_values(shape, *site.cloud.T)
        yield (
            template,
            screen.grid(template),
            np.column_stack([args, np.zeros(len(args))]),
        )


@dataclass
class Moment:
    gram: np.ndarray
    rhs: np.ndarray
    norm: float

    @classmethod
    def from_site(cls, site):
        m = site.prof.project(site.weighted)
        r = site.prof.residual
        return cls(m.T @ m, m.T @ r, float(r @ r))

    def scores(self, values):
        """One signed amplitude, after projecting away the refit directions."""
        denom = np.sum((values @ self.gram) * values, axis=1) * self.norm
        good = denom > 1e-24 * self.norm
        result = np.zeros(len(values))
        result[good] = (values[good] @ self.rhs) ** 2 / denom[good]
        return np.clip(result, 0.0, 1.0)


def _shortlist(op, source, site, menu, moment, old):
    shape = formula.compile_form(operations.bind(op, "X"))
    # Diagnose unsupported operators before considering any sample statistics.
    allowed = set(operators._DIRECT) | set(operators._BINARY) | {"X", "C", "number"}
    if not shape.tree.names() <= allowed:
        return [], "no_continuous_implementation"
    trials = []
    for c in screen.C_VALUES if shape.parameters else (0.0,):
        try:
            shape.values(0.0, 0.0, [c] if shape.parameters else [])
        except ValueError:
            continue
        for template, settings, argument in menu:
            try:
                operations.bind(op, template)
            except ValueError:
                continue
            v, valid = screen._effects(shape.tree, argument, c)
            if valid.any():
                data = v[valid, :-1] - v[valid, -1:]
                scores = moment.scores(data)
                legal = settings[valid]
                for at, score in enumerate(scores):
                    if score <= 1e-12:
                        continue
                    values = legal[at].tolist()
                    if shape.parameters:
                        values.append(c)
                    trials.append((float(score), template, values))
    trials.sort(key=lambda r: -round(r[0], TIE_DIGITS))
    examined = set()
    candidates = []
    for _estimate, template, values in trials:
        if template in examined:
            continue
        term = {
            "operation": op,
            "template": template,
            "settings": values,
            "port": site.port,
            "axes": site.axes,
            "source": source,
        }
        if _key(term) in old:
            continue
        try:
            operators.checked(op, template, tuple(values))
        except (ValueError, ArithmeticError):
            continue
        examined.add(template)
        # The coarse cover may preserve the direction but mis-rank its scale.
        # Rescore every allowed scale of the same direction on actual knots.
        end = len(values) - int(bool(shape.parameters))
        count = 1 if template in screen.RATIOS else end
        direction = np.array(values[:count]) / np.max(np.abs(values[:count]))
        alternatives = {
            tuple((direction * s).tolist() + values[count:]) for s in screen.SCALES
        }
        for hint, name, params in trials:
            if template != name or tuple(params) not in alternatives:
                continue
            alt = term | {"settings": params}
            if _key(alt) in old:
                continue
            try:
                y = operators.numerical(alt, *site.positions.T)
            except (ValueError, ArithmeticError):
                continue
            candidates.append((alt, hint, y))
        if len(examined) == 2:
            break
    return candidates, "shortlisted" if candidates else "no_safe_informative_setting"


@dataclass
class Candidate:
    term: dict
    score: float
    estimate: float
    unit: np.ndarray

    def record(self):
        return {"term": self.term, "score": self.score, "compressed": self.estimate}


def _order(c: Candidate):
    return (-round(c.score, TIE_DIGITS), c.term["source"] != "bank", _key(c.term))


def pool(site: placement.Site, old: list, proposals=None):
    """At most two different argument templates per operation reach rescoring."""
    operations_seen = set()
    tried = {_key(t) for t in old}
    proposals = [] if proposals is None else proposals
    entries = [("bank", op) for op in policies.LIBRARY] + [
        ("20b", op) for op in proposals
    ]
    moment = Moment.from_site(site)
    menu = list(_menu(site))
    summary = []
    trials = []
    for source, text in entries:
        receipt = {"source": source}
        summary.append(receipt)
        try:
            op = operations.normalize(text)
            receipt["operation"] = op
            if op in operations_seen:
                receipt["status"] = "duplicate_operation"
                continue
            operations_seen.add(op)
            points, status = _shortlist(op, source, site, menu, moment, tried)
        except (ValueError, TypeError, ArithmeticError, RecursionError):
            receipt["status"] = "invalid_operation"
            continue
        receipt["status"] = status
        receipt["count"] = len(points)
        trials.extend(points)
    if not trials:
        return [], summary
    # Separate matrices keep the deterministic trials bit-identical when 20B
    # adds columns. This matters for exact sharing between the two arms.
    good = []
    for source in ("bank", "20b"):
        same = [row for row in trials if row[0]["source"] == source]
        if same:
            good.extend(_rescore(site, same))
    return sorted(good, key=_order), summary


def _rescore(site, trials):
    values = np.column_stack([v for _, _, v in trials])
    raw = site.exact(values)
    prof = site.prof
    q = prof.project(raw)
    norms = np.linalg.norm(q, axis=0)
    orig = np.linalg.norm(raw, axis=0)
    r = prof.residual
    mag = float(np.linalg.norm(r))
    good = []
    for i, (t, hint, _) in enumerate(trials):
        if norms[i] < 1.0e-10 * max(orig[i], 1e-8) or mag <= 1e-14:
            continue
        unit = q[:, i] / norms[i]
        score = min(1.0, float(unit @ r / mag) ** 2)
        if score <= 1e-12:
            continue
        # A unit displacement may move the linearized forecast by twice the
        # remaining error, with a hard cap on total forcing and gain magnitude.
        radius = min(2 * mag / orig[i], 1e8, 1e6 / max(1.0, np.max(abs(values[:, i]))))
        if not 1e-14 < radius <= 1e8:
            continue
        good.append(Candidate(t | {"radius": float(radius)}, score, hint, unit))
    return good


def allocate(candidates, *, include_lm):
    """Each shortlisted operation gets at most one nonlinear attempt."""
    chosen = []
    for item in candidates:
        if item.term["source"] != "bank" and not include_lm:
            continue
        if any(
            item.term["operation"] == prior.term["operation"]
            or abs(item.unit @ prior.unit) > SAME
            for prior in chosen
        ):
            continue
        chosen.append(item)
        if len(chosen) == 3:
            break
    return [c.record() for c in chosen]


def match(winners, reference):
    """Use the same objective and block for an edit shared between B and C."""
    slots = [None] * 3
    extras = []
    for item in winners:
        if item in reference:
            slots[reference.index(item)] = item
        else:
            extras.append(item)
    for item in extras:
        slots[slots.index(None)] = item
    return slots
