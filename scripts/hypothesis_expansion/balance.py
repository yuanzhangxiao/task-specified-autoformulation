"""Exact sufficient proofs and necessary checks for a nonlinear removal law."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q

from . import certificate as cert
from . import rational as ar


def order(f: ar.Map) -> int:
    """Valuation of a nonzero regular map at zero."""
    return next(i for i, c in enumerate(f.num) if c)


@dataclass(frozen=True)
class Law:
    drive: ar.Map
    loss: ar.Map
    readout: ar.Map

    def __post_init__(self):
        for f in (self.drive, self.loss, self.readout):
            f.check()
        if len(self.loss.num) <= len(self.loss.den):
            raise ValueError("Bounded loss cannot balance all gains")

    def powers(self) -> tuple[int, int, int]:
        return order(self.drive), order(self.readout), order(self.loss)

    def shape(self) -> tuple:
        """Remove changes of latent units, gain and time, keeping readout units."""
        q = order(self.readout)
        c = ar.leading(self.readout.num)

        def poly(a: ar.Poly, shift: int = 0):
            return tuple(
                (x < 0, abs(x) ** q / c ** (i - shift)) for i, x in enumerate(a)
            )

        def maps(f: ar.Map):
            return (ar.scale(f.num, 1 / ar.leading(f.num)), f.den)

        num, den = maps(self.loss)
        return (
            maps(self.drive),
            poly(num, order(self.loss)),
            poly(den),
            poly(self.readout.num),
            poly(self.readout.den),
        )


def parse(spec: dict) -> Law:
    return Law(*(ar.parse(spec[k]) for k in ("drive", "loss", "readout")))


def witness(claim: dict) -> dict:
    if cert.restriction(claim) != "small_step":
        raise ValueError("Expected an eligible balance claim")
    return {
        "drive": "v" if claim["doubling"] == cert.TWICE else "v/(1+v)",
        "loss": "v**2",
        "readout": "v**2",
    }


def _power(p: ar.Poly, n: int) -> ar.Poly:
    res = ar.ONE
    for _ in range(n):
        res = ar.mul(res, p)
    return res


def _sign(p: ar.Poly) -> int | None:
    if p == ar.ZERO:
        return 0
    sign = 1 if ar.leading(p) > 0 else -1
    clean = ar.scale(p, sign)
    if min(clean) >= 0 or (len(clean) <= 2 * ar.LIMIT + 1 and ar.positive(clean)):
        return sign
    return None


def _log(f: ar.Map) -> tuple[ar.Poly, ar.Poly]:
    """Represent f'/f on positive arguments. The denominator is positive there."""
    p, d = f.num, f.den
    return ar.add(
        ar.mul(ar.derivative(p), d), ar.scale(ar.mul(p, ar.derivative(d)), -1)
    ), ar.mul(p, d)


def certify_doubling(law: Law) -> str | None:
    """Use t**q versus 2**r, and monotonicity of R**r / B**q.

    At two step sizes with z' > z denoting the second steady state,
    B(z')/B(z)=t=F(2x)/F(x). If R**r/B**q decreases, then
    (R(z')/R(z))**r < t**q. Reverse the inequality for an increasing
    ratio. Constant ratios and exact doubling are separate cases.
    """
    _, q, r = law.powers()
    n, d = law.drive.num, law.drive.den
    step = _sign(
        ar.add(
            _power(ar.mul(ar.twice(n), d), q),
            ar.scale(_power(ar.mul(n, ar.twice(d)), q), -(2**r)),
        )
    )
    nr, dr = _log(law.readout)
    nb, db = _log(law.loss)
    shape = _sign(ar.add(ar.scale(ar.mul(nr, db), r), ar.scale(ar.mul(nb, dr), -q)))
    if None in (step, shape):
        return None
    if step == shape == 0:
        return cert.TWICE
    if min(step, shape) >= 0:
        return cert.MORE
    if max(step, shape) <= 0:
        return cert.LESS
    return None


def counterexample(law: Law, predicted: str) -> dict | None:
    """Bracket the doubled equilibrium with rationals. No numerical tolerance."""
    for x in (Q(1), Q(1, 8), Q(8)):
        for z in (Q(1), Q(1, 8), Q(8)):
            gain = law.loss(z) / law.drive(x)
            goal = gain * law.drive(2 * x)
            target = 2 * law.readout(z)
            low = z
            high = 2 * z
            for _ in range(24):
                if law.loss(high) >= goal:
                    break
                high *= 2
            else:
                continue
            for _ in range(28):
                if (
                    law.readout(low) > target
                    or (predicted == cert.LESS and law.readout(low) == target)
                    or (predicted == cert.TWICE and law.readout(high) < target)
                ):
                    return {
                        "x": str(x),
                        "gain": str(gain),
                        "z": str(z),
                        "lower": str(low),
                        "upper": str(high),
                    }
                if law.readout(high) < target:
                    break
                middle = (low + high) / 2
                at = law.loss(middle)
                if at <= goal:
                    low = middle
                if at >= goal:
                    high = middle
            if (
                law.loss(high) == goal
                and predicted == cert.LESS
                and law.readout(high) == target
            ):
                return {
                    "x": str(x),
                    "gain": str(gain),
                    "z": str(z),
                    "lower": str(high),
                    "upper": str(high),
                }
    return None


def assess(claim: dict, law: Law) -> dict:
    """Restrict to the follow-up cohort and keep failures distinct from unknowns."""
    if cert.restriction(claim) != "small_step":
        raise ValueError("Unexpected request")
    p, q, r = law.powers()
    want = claim["doubling"]
    base = {"powers": [p, q, r]}
    if q < 2:
        return base | {"status": "nonzero_initial_slope"}
    if p * q > r or (p * q < r and want == cert.TWICE):
        return base | {"status": "incompatible_small_step"}
    word = certify_doubling(law)
    if word:
        return base | {
            "status": "certified" if word == want else "wrong_doubling",
            "actual": word,
        }
    example = counterexample(law, want)
    if example:
        return base | {"status": "finite_counterexample", "counterexample": example}
    return base | {"status": "unresolved"}
