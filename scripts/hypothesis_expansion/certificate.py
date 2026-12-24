"""Certify signed step and pulse predictions, before any gain or time scale fit."""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from fractions import Fraction as Q

from scripts.latent_predictions import first, signatures

from . import families
from . import rational as ar

TWICE = "twice"
LESS = "less_than_twice"
MORE = "more_than_twice"
GRID = tuple(Q(2) ** i for i in range(-3, 4))
GAINS = (Q(1, 4), Q(1), Q(4))


def pattern(item: dict) -> tuple[str, ...]:
    values = tuple(item[k] for k in first.VALUES)
    if any(
        s not in opts for s, opts in zip(values, first.VALUES.values(), strict=True)
    ):
        raise ValueError("Unknown property")
    return values


def matches(item: dict, prediction: dict) -> bool:
    return all(item[k] == "unknown" or item[k] == prediction[k] for k in first.VALUES)


@dataclass(frozen=True)
class Family:
    stages: int
    drive: ar.Map
    readout: ar.Map
    direct: ar.Map
    speed: ar.Map

    def __post_init__(self) -> None:
        if self.stages not in (1, 2):
            raise ValueError("Unsupported stage count")
        self.drive.check()
        self.readout.check()
        self.direct.check(optional=True)
        self.speed.check(speed=True)

    def edges(self, *, slope_after=False) -> dict:
        """The off-edge slope describes the response following any direct jump."""
        flat = self.stages == 2 or self.readout.num[:2] == (Q(0), Q(0))
        after = (
            "stationary"
            if not self.speed.num[0]
            else "declining"
            if self.stages == 1
            else "rising"
        )
        return {
            "onset": (
                "jump"
                if not self.direct.zero
                else "flat_tangent"
                if flat
                else "nonzero_slope"
            ),
            "after": after if self.direct.zero or slope_after else "jump",
        }

    def effect(self, x: Q, gain: Q) -> Q:
        return self.readout(gain * self.drive(x)) + self.direct(x)

    def doubling_at(self, x: Q, gain: Q) -> str:
        diff = self.effect(2 * x, gain) - 2 * self.effect(x, gain)
        return MORE if diff > 0 else LESS if diff < 0 else TWICE

    def key(self) -> str:
        """Canonical rational maps. Include every constant affecting the fit box."""

        def code(field):
            return (
                ",".join(str(x) for x in field.num)
                + "/"
                + ",".join(str(x) for x in field.den)
            )

        return "|".join(
            [str(self.stages), *(code(getattr(self, k)) for k in families.FIELDS)]
        )

    def shape(self) -> tuple:
        """Ignore positive unit changes of latent, gain and time for novelty only.

        If the first term of R is c*v**p, normalize its argument by
        c**(-1/p). Store the sign and p-th power of each normalized
        coefficient to avoid algebraic numbers.
        """

        def scaled(field):
            return (ar.scale(field.num, 1 / ar.leading(field.num)), field.den)

        r = self.readout
        power = next(i for i, c in enumerate(r.num) if c)
        c = r.num[power]

        def normalized(poly):
            return tuple((v < 0, abs(v) ** power / c**i) for i, v in enumerate(poly))

        return (
            self.stages,
            scaled(self.drive),
            normalized(r.num),
            normalized(r.den),
            self.direct,
            scaled(self.speed),
        )


def compile_family(row: dict) -> Family:
    if row["stages"] not in ("one", "two"):
        raise ValueError("No family")
    return Family(
        1 if row["stages"] == "one" else 2, *(ar.parse(row[k]) for k in families.FIELDS)
    )


def doubling_polynomial(f: Family) -> tuple[ar.Poly, ...]:
    """Numerator in y=gF(x)>0 after clearing positive denominators.

    Write t=F(2x)/F(x)=B/C. At each x, y is free since g>0.
    Return the coefficients of R(t*y)-2R(y)+D(2x)-2D(x) after
    multiplication by C**m Q_R(t*y) Q_R(y) Q_D(2x) Q_D(x).
    """
    drive, d, r = f.drive, f.direct, f.readout
    mul = ar.mul
    b = mul(ar.twice(drive.num), drive.den)
    c = mul(ar.twice(drive.den), drive.num)
    dn = ar.add(mul(ar.twice(d.num), d.den), ar.scale(mul(d.num, ar.twice(d.den)), -2))
    dd = mul(ar.twice(d.den), d.den)
    m = max(len(r.num), len(r.den)) - 1
    p = r.num + (Q(0),) * (m + 1 - len(r.num))
    q = r.den + (Q(0),) * (m + 1 - len(r.den))
    terms = [ar.ZERO] * (2 * m + 1)
    for i in range(m + 1):
        powers = ar.ONE
        for a in (b,) * i + (c,) * (m - i):
            powers = mul(powers, a)
        for j in range(m + 1):
            diff = ar.add(
                ar.scale(dd, p[i] * q[j] - 2 * q[i] * p[j]), ar.scale(dn, q[i] * q[j])
            )
            terms[i + j] = ar.add(terms[i + j], mul(powers, diff))
    return tuple(terms)


@functools.lru_cache(maxsize=2048)
def certify_doubling(f: Family) -> str | None:
    """A sufficient sign test. Return unknown if mixed signs defeat the proof."""
    nonzero = [p for p in doubling_polynomial(f) if p != ar.ZERO]
    if not nonzero:
        return TWICE
    for sign, word in [(1, MORE), (-1, LESS)]:

        def sign_proved(poly: ar.Poly, factor=sign) -> bool:
            if all(v * factor >= 0 for v in poly):
                return True
            return len(poly) <= 2 * ar.LIMIT + 1 and ar.positive(ar.scale(poly, factor))

        if all(sign_proved(p) for p in nonzero):
            return word
    return None


def prediction(f: Family, *, slope_after=False) -> dict:
    return f.edges(slope_after=slope_after) | {"doubling": certify_doubling(f)}


def assess(claim: dict, f: Family) -> dict:
    """Primary proof, explicit counterexamples and scale sensitivity are separate."""
    pattern(claim)
    pred = prediction(f)
    required = claim["doubling"]
    grid = [(x, g, f.doubling_at(x, g)) for x, g in itertools.product(GRID, GAINS)]
    if pred["doubling"] and any(d != pred["doubling"] for _, _, d in grid):
        raise ArithmeticError("Symbolic and exact pointwise conclusions differ")
    witness = next(
        (
            {"step": float(x), "gain": float(g), "actual": d}
            for x, g, d in grid
            if required not in ("unknown", d)
        ),
        None,
    )
    bad = [
        k
        for k in first.VALUES
        if claim[k] != "unknown"
        and pred[k] != claim[k]
        and (pred[k] is not None or witness)
    ]
    point = f.doubling_at(Q(1), Q(1))
    unit = matches(claim, pred | {"doubling": point})
    return {
        "prediction": pred,
        "contradictions": bad,
        "counterexample": witness,
        "status": (
            "certified"
            if matches(claim, pred)
            else "counterexample"
            if bad
            else "inconclusive"
        ),
        "unit": unit,
        "grid": unit and witness is None,
        "slope_after": matches(claim, prediction(f, slope_after=True)),
        "grid_doubling": sorted({d for _, _, d in grid}),
    }


def restriction(item: dict) -> str | None:
    """Necessary and sufficient exclusions for this interface, not all ODEs."""
    onset, doubling, after = pattern(item)
    if doubling == "unchanged":
        return "strictly_increasing"
    if (onset == "jump" and after not in ("jump", "unknown")) or (
        after == "jump" and onset not in ("jump", "unknown")
    ):
        return "edge_discontinuity"
    if onset == "nonzero_slope" and after == "rising":
        return "serial_flat_start"
    if onset == "flat_tangent" and after == "declining" and doubling in (LESS, TWICE):
        return "small_step"
    return None


@functools.lru_cache(maxsize=1)
def menu() -> list:
    """Deterministic finite control, simplest match per prediction."""
    serial = ("one", "two")
    drive = ("v", "v**2", "v/(1+v)")
    readout = ("v", "v**2")
    speed = ("1", "v")
    direct = ("0", *drive)
    rows = []
    for n, x, r, a, d in itertools.product(serial, drive, readout, speed, direct):
        spec = {"stages": n, "drive": x, "readout": r, "speed": a, "direct": d}
        cost = sum([n != "one", x != "v", r != "v", a != "1", d != "0"])
        f = compile_family(spec)
        rows.append((cost, spec, f, prediction(f)))
    return sorted(rows, key=lambda row: row[0])


def control(item: dict) -> dict | None:
    row = next((spec for _, spec, _, pred in menu() if matches(item, pred)), None)
    if (row is None) != (restriction(item) is not None):
        raise ArithmeticError("Constructive feasibility check failed")
    return row


def original() -> dict:
    """Reconstitute the four original operators and verify their signatures."""
    result = {}
    for kind, (two, sat) in signatures.OPERATORS.items():
        spec = {
            "stages": "two" if two else "one",
            "drive": "v/(1+v)" if sat else "v",
            "readout": "v",
            "speed": "1",
            "direct": "0",
        }
        if prediction(compile_family(spec)) != signatures.signature(kind):
            raise ArithmeticError("Original certification failed")
        result[kind] = spec
    return result
