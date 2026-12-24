"""Admit static maps on a numerical safety grid, then recheck at every use."""

from __future__ import annotations

import contextlib
import re
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar

from scripts.open_expansion.formula import DomainError, compile_form

NATIVE = ("X", "X^2", "X^3", "tanh(A*X)", "sin(A*X)", "X/(1+A*abs(X))")
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
RANGE = (0.125, 8.0)
PROBES = np.unique(
    np.r_[
        np.linspace(-6, 6, 241),
        0.0,
        -np.geomspace(0.00001, 2, 19),
        np.geomspace(0.00001, 2, 19),
    ]
)


def expression(v: str) -> str:
    """Strip only explicit unary notation. Preserve coefficients and parentheses."""
    if not isinstance(v, str) or not 1 <= len(v) <= 512 or not v.isprintable():
        raise ValueError("Expected one bounded expression")
    f = re.sub(r"^\s*f\s*\(\s*X\s*\)\s*=\s*", "", v)
    f = re.sub(r"\bx\b", "X", f.strip())
    tree = compile_form(f)
    if tree.tree.names() & {"Y", "B", "C"}:
        raise ValueError("Only the inserted argument and A may vary")
    return f


@lru_cache(maxsize=2048)
def variable(text: str) -> bool:
    return bool(compile_form(text).parameters)


def transform(text: str, x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """At zero all forced contributions vanish. An offset is fitted jointly."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("A is positive")
    if text == "X":
        return x
    form = compile_form(text)
    if form.tree.names() & {"Y", "B", "C"}:
        raise ValueError("Invalid unary arguments")
    parameters = (scale,) if form.parameters else ()
    out = form.values(x, 0, parameters) - form.values(0.0, 0.0, parameters)
    if (
        np.shape(out) != x.shape
        or not np.isfinite(out).all()
        or np.max(np.abs(out)) > 1e10
    ):
        raise DomainError("Unusable static response")
    return out


def normalized(text: str, scale: float = 1.0) -> np.ndarray:
    """Fingerprint up to an additive constant and sign or gain."""
    values = transform(text, PROBES, scale)
    size = np.linalg.norm(values)
    if size < 1e-10:
        raise DomainError("Constant or negligible")
    return values / size


@lru_cache(maxsize=4096)
def probes(text):
    values = []
    for scale in SCALES if variable(text) else (1.0,):
        with contextlib.suppress(DomainError, FloatingPointError):
            values.append((scale, normalized(text, scale)))
    return tuple(values)


def _same(a, b):
    return min(np.linalg.norm(a - b), np.linalg.norm(a + b)) <= 1e-7


@lru_cache(maxsize=32)
def reference(text):
    """Search within the numerical range the ordinary fitter can use."""
    grid = np.geomspace(*RANGE, 129)
    if not variable(text):
        grid = [1.0]
    pairs = []
    for a in grid:
        with contextlib.suppress(DomainError, ArithmeticError):
            pairs.append((float(a), normalized(text, a)))
    if not pairs:
        return np.empty(0), np.empty((0, len(PROBES)))
    return np.array([v[0] for v in pairs]), np.stack([v[1] for v in pairs])


def matches(value, text):
    scales, family = reference(text)
    if not len(scales):
        return False
    i = int(np.argmax(np.abs(family @ value)))
    if _same(value, family[i]):
        return True
    if len(scales) == 1:
        return False

    def difference(a):
        try:
            vec = normalized(text, a)
        except (ArithmeticError, DomainError):
            return 1.0e30
        return min(
            float(np.linalg.norm(vec - value)), float(np.linalg.norm(vec + value))
        )

    lo, hi = scales[max(0, i - 1)], scales[min(i + 1, len(scales) - 1)]
    fit = minimize_scalar(
        difference,
        method="bounded",
        bounds=(lo, hi),
        options={"xatol": 1e-11, "maxiter": 70},
    )
    return fit.fun <= 1.0e-7


@lru_cache(maxsize=4096)
def equivalent(u, v):
    """An empirical containment diagnostic, never a symbolic identity theorem."""
    return bool(probes(u)) and all(matches(value, v) for _, value in probes(u))


def native_at(text, scale):
    """A new family may reduce to an ordinary law at its fitted parameter."""
    if text in NATIVE:
        return text
    value = normalized(text, scale)
    return next((f for f in NATIVE if matches(value, f)), None)


def admissible(text: str, scale: float) -> bool:
    try:
        normalized(text, scale)
    except (ValueError, ArithmeticError):
        return False
    return True


def review(states: list, groups: dict):
    """Credit each usable extra operation once on a proposed link."""
    extra = {}
    log = []
    for j, s in enumerate(states, 1):
        key = f"h{j}"
        eligible = []
        for raw in groups.get(key, []):
            row = {"raw": raw, "route": key}
            try:
                f = expression(raw)
                if not probes(f):
                    raise DomainError("No usable scale")
                duplicate = next(
                    (r for r in (*NATIVE, *eligible) if equivalent(f, r)), None
                )
                row.update(
                    text=f,
                    status="usable" if not duplicate else "equivalent",
                    match=duplicate,
                    scales=[scale for scale, _ in probes(f)],
                )
                if not duplicate:
                    eligible.append(f)
            except (ValueError, ArithmeticError, RecursionError) as e:
                row.update(status="rejected", reason=type(e).__name__)
            log.append(row)
        if eligible:
            extra[s["driver"], s["mode"]] = tuple(eligible)
    return extra, log
