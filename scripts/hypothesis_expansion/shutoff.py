"""Post-hoc implications of each isolated response. Never read fit scores here."""

from __future__ import annotations

from fractions import Fraction

from . import balance, certificate, supplement
from . import rational as ar


def _logarithmic(p: ar.Poly, s: ar.Poly) -> tuple[ar.Poly, ar.Poly]:
    """Return the rational derivative of log(p/s) for strictly positive p,s."""
    numerator = ar.add(
        ar.mul(ar.derivative(p), s), ar.scale(ar.mul(p, ar.derivative(s)), -1)
    )
    return numerator, ar.mul(p, s)


def scale_free(loss: ar.Map, readout: ar.Map, power: Fraction) -> bool:
    """Certify B R'/R = c R**power on z>0, with a positive constant c.

    Differentiate the logarithm and clear positive denominators. This avoids
    fractional powers and comparing recovery curves at selected time points.
    """
    p, s = _logarithmic(readout.num, readout.den)
    n, d = _logarithmic(ar.mul(loss.num, p), ar.mul(loss.den, s))
    return ar.mul(n, s) == ar.scale(ar.mul(d, p), power)


def describe(spec: dict) -> dict:
    """Test for a plateau and exact single-scale relaxation after pulse removal.

    Times begin immediately after any jump. The ratio is t(quarter)/t(half)
    of the remaining effect. Two-stage cascades initially rise after shutoff,
    unless the rate freezes. No falling response is imputed to either case.
    """
    result = {"plateau": supplement.plateau(spec)}
    if "loss" in spec:
        law = balance.parse(spec)
        loss, readout = law.loss, law.readout
        result.update(states=1, direct=False)
    else:
        law = certificate.compile_family(spec)
        result.update(states=law.stages, direct=not law.direct.zero)
        rate = law.speed.num[0]
        if not rate:
            return result | {"recovery": "stationary"}
        if law.stages == 2:
            return result | {"recovery": "delayed_peak"}
        loss, readout = ar.Map(ar.scale(ar.X, rate)), law.readout
    r, q = balance.order(loss), balance.order(readout)
    power = Fraction(r - 1, q)
    exact = scale_free(loss, readout, power)
    result.update(orders=[q, r], exact=exact, power=str(power))
    if power:
        result.update(recovery="power_decay", exponent=str(1 / power))
    else:
        result.update(recovery="exponential")
    if exact:
        result["ratio"] = 1 + 2 ** float(power)
    return result


def contrasts(
    slots: list, tests: dict, second: dict | None, whole: dict | None
) -> list:
    """Find same-claim alternatives with different provable properties.

    Treat a missing quarter-time proof as unknown. Distinguishability here
    presumes access to the isolated contribution, not the total target.
    """
    candidates = []
    for i, row in enumerate(slots):
        for name in ("primary", "direct"):
            candidates.append((i, name, row["offers"]))
    checks = {}
    for item in (second or {}).get("offers", []):
        i = item["slot"]
        checks[i] = item["checks"]
        for name in ("plain", "guided"):
            candidates.append((i, name, checks[i]))
    for item in (whole or {}).get("offers", []):
        i = item["slot"]
        candidates.append((i, "whole", checks[i] | {"whole": item["result"]}))
    rows = []
    for slot, arm, offers in candidates:
        control = offers.get("control", {}).get("id")
        proposed = offers.get(arm, {}).get("id")
        if not control or not proposed:
            continue
        a, b = tests[control], tests[proposed]
        has_shape = "ratio" in a and "ratio" in b and a["power"] != b["power"]
        rows.append(
            {
                "slot": slot,
                "source": arm,
                "control": control,
                "proposed": proposed,
                "plateau": a["plateau"] != b["plateau"],
                "different_ratio": has_shape,
            }
        )
    return rows
