"""System-specific science for the benchmark expansion (development, not released).

Each system keeps its laws, operating point, channels, changed law and public
clause here. All arrays are vectorized over events: states have shape
``(n_states, n_events)`` and inputs ``(n_inputs, n_events)``.

Two transcriptions of every law exist on purpose: the NumPy right-hand side used
by the reference integrator and the expression strings used by the project's
candidate simulator in the export round trip.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from math import asin, pi, sqrt

import numpy as np
from scipy.optimize import brentq

LAWS = ("canonical", "changed")
CHANGE_AMPLITUDE = 0.35
ODEBENCH = {
    "repository": "https://github.com/sdascoli/odeformer",
    "file": "odeformer/odebench/strogatz_equations.py",
    "commit": "32dd990839ae",
    "file_sha256": "06bbb9dae2886a82f0a1d4b0cd062d063241bcfed56c01ef2a3a01d863bcf8b4",
    "licence": "MIT (LICENSE.txt, Copyright (c) 2023 Stephane d'Ascoli)",
}
STROGATZ = "S. H. Strogatz, Nonlinear Dynamics and Chaos, 2nd ed. (2015)"


@dataclass(frozen=True)
class Quantity:
    """One state, output or input with a stable identity across renderings."""

    key: str
    unit: str
    description: str
    domain: str = "unspecified"  # positive | nonnegative | unspecified


def modulator(z, center: float, width: float):
    """Flux multiplier with value one and zero slope at the computed operating level.

    The operating point, the shared preparation and the local linear dynamics are
    unchanged; responses to larger excursions differ. Bounded in [0.65, 1.35].
    """
    return 1.0 + CHANGE_AMPLITUDE * np.tanh((z - center) / width) ** 3


def modulator_text(symbol: str, center: float, width: float) -> str:
    return f"(1 + {CHANGE_AMPLITUDE!r}*tanh(({symbol} - {center!r})/{width!r})**3)"


@dataclass
class System:
    """Base class. Subclasses define the laws; shared code never branches on key."""

    key: str = ""
    title: str = ""
    field_name: str = ""
    states: tuple[Quantity, ...] = ()
    inputs: tuple[Quantity, ...] = ()
    hard: tuple[str, ...] = ()
    easy: tuple[str, ...] = ()
    nominal: tuple[float, ...] = ()
    delta: tuple[float, ...] = ()
    scale: float = 1.0  # physical time per template unit
    time_unit: str = "dimensionless time units"
    shift_keys: tuple[str, ...] = ()
    shift_fraction: float = 0.3  # one shift unit = fraction x |nominal observed level|
    shift_absolute: dict = field(
        default_factory=dict
    )  # used where the nominal level is zero
    equilibrium_preparation: bool = True
    clause_named: tuple[str, ...] = ()
    clause_anonymous: tuple[str, ...] = ()
    named_context: str = ""
    provenance: dict = field(default_factory=dict)
    canonical_text: tuple[str, ...] = ()
    changed_text: str = ""

    # ----- laws -------------------------------------------------------------
    def rhs(self, x: np.ndarray, u: np.ndarray, law: str) -> np.ndarray:
        raise NotImplementedError

    def output_values(self, x: np.ndarray, u: np.ndarray) -> dict[str, np.ndarray]:
        """Measurable quantities; by default each output is a state coordinate."""
        index = self.state_index
        return {k: x[index[k]] for k in self.easy}

    def equilibrium(self, u: np.ndarray, law: str) -> np.ndarray | None:
        """Exact or root-found equilibrium at constant input; None if not defined."""
        return None

    def preparation(self, law: str) -> np.ndarray:
        """Shared internal preparation: the equilibrium at nominal input."""
        x = self.equilibrium(np.asarray(self.nominal, float), law)
        if x is None:
            raise ValueError("system needs an explicit preparation")
        return x

    def expressions(self, law: str) -> dict[str, str]:
        raise NotImplementedError

    def output_expressions(self) -> dict[str, str]:
        return {k: k for k in self.easy}

    def valid(self, x: np.ndarray) -> np.ndarray:
        """Domain check per event over all knots; subclasses add physical bounds.

        ``x`` has shape (n_states, n_events) or (n_states, n_events, n_knots).
        """
        ok = np.all(np.isfinite(x), axis=0)
        for i, q in enumerate(self.states):
            if q.domain == "positive":
                ok &= x[i] > 0
            elif q.domain == "nonnegative":
                ok &= x[i] >= -1e-12
        return _per_event(ok)

    # ----- helpers ----------------------------------------------------------
    @property
    def state_index(self) -> dict[str, int]:
        return {q.key: i for i, q in enumerate(self.states)}

    def shift_unit(self) -> dict[str, float]:
        prep = self.preparation("canonical")
        index = self.state_index
        return {
            k: self.shift_absolute.get(
                k, self.shift_fraction * abs(float(prep[index[k]]))
            )
            for k in self.shift_keys
        }

    def quantity(self, key: str) -> Quantity:
        for q in (*self.states, *self.inputs, *self.extra_outputs()):
            if q.key == key:
                return q
        raise KeyError(key)

    def extra_outputs(self) -> tuple[Quantity, ...]:
        return ()

    def jacobian(self, x: np.ndarray, u: np.ndarray, law: str) -> np.ndarray:
        """Central differences on the reference right-hand side."""
        n = len(x)
        out = np.empty((n, n))
        for j in range(n):
            h = 1e-6 * max(1.0, abs(x[j]))
            up, dn = x.copy(), x.copy()
            up[j] += h
            dn[j] -= h
            out[:, j] = (
                self.rhs(up[:, None], u[:, None], law)[:, 0]
                - self.rhs(dn[:, None], u[:, None], law)[:, 0]
            ) / (2 * h)
        return out


def _per_event(ok: np.ndarray) -> np.ndarray:
    return ok.reshape(ok.shape[0], -1).all(axis=1) if ok.ndim > 1 else ok


def _root(f, lo: float, hi: float) -> float:
    return brentq(f, lo, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500)


# --------------------------------------------------------------------------- A1
@dataclass
class Glycolysis(System):
    a: float = 0.15

    def __post_init__(self):
        self.key, self.title, self.field_name = (
            "A1",
            "glycolytic oscillator",
            "biochemistry",
        )
        self.states = (
            Quantity("ADP", "dimensionless", "ADP concentration", "positive"),
            Quantity(
                "F6P",
                "dimensionless",
                "fructose-6-phosphate (F6P) concentration",
                "positive",
            ),
        )
        self.inputs = (
            Quantity("F6P_supply", "dimensionless rate", "commanded F6P supply rate"),
        )
        self.hard, self.easy = ("ADP",), ("ADP", "F6P")
        self.nominal, self.delta, self.scale = (0.7,), (0.3,), 2.0
        self.shift_keys = ("ADP",)
        self.named_context = "a continuously fed glycolysis reaction in a yeast extract"
        self.clause_named = (
            "a causal pathway through which the F6P supply contributes to ADP through "
            "an "
            "internal F6P pool that evolves over time",
        )
        self.clause_anonymous = (
            "a causal pathway through which input u01 contributes to v01 through an "
            "internal pool that evolves over time",
        )
        self.provenance = {
            "source": f"ODEBench entry 39 ({STROGATZ}, p. 207)",
            "original": (
                "-x_0 + c_0*x_1 + x_0^2*x_1 | c_1 - c_0*x_1 - x_0^2*x_1; c = (2.4, "
                "0.07)"
            ),
            "changes": [
                "kinetic constant c_0: 2.4 -> 0.15 (at 2.4 the ADP^2 term is "
                "negligible "
                "and the dynamics are essentially linear)",
                "supply c_1 becomes the commanded input; nominal 0.07 -> 0.7",
                "time scale 2 per template unit (horizon 120)",
            ],
        }
        self.canonical_text = (
            "dADP/dt = -ADP + (a + ADP^2) F6P",
            "dF6P/dt = b(t) - (a + ADP^2) F6P,  a = 0.15",
        )
        self.changed_text = (
            "conversion flux (a + ADP^2) F6P multiplied in both balances by "
            "1 + 0.35 tanh^3((F6P - F6P*)/(0.2 F6P*)), F6P* = 0.7/0.64"
        )

    @cached_property
    def center(self) -> float:
        return 0.7 / (self.a + 0.49)

    def flux(self, x, law):
        j = (self.a + x[0] ** 2) * x[1]
        return (
            j * modulator(x[1], self.center, 0.2 * self.center)
            if law == "changed"
            else j
        )

    def rhs(self, x, u, law):
        j = self.flux(x, law)
        return np.array([-x[0] + j, u[0] - j])

    def equilibrium(self, u, law):
        b = float(u[0])
        if b <= 0:
            return None
        if law == "canonical":
            return np.array([b, b / (self.a + b * b)])
        f6p = _root(
            lambda y: (self.a + b * b)
            * y
            * modulator(y, self.center, 0.2 * self.center)
            - b,
            1e-9,
            50.0,
        )
        return np.array([b, f6p])

    def expressions(self, law):
        j = "(0.15 + ADP**2)*F6P"
        if law == "changed":
            j += "*" + modulator_text("F6P", self.center, 0.2 * self.center)
        return {"ADP": f"-ADP + {j}", "F6P": f"F6P_supply - {j}"}


# --------------------------------------------------------------------------- A2
@dataclass
class Cima(System):
    def __post_init__(self):
        self.key, self.title, self.field_name = (
            "A2",
            "chlorine dioxide-iodine reaction",
            "chemistry",
        )
        self.states = (
            Quantity(
                "iodide", "dimensionless", "iodide (I-) concentration", "positive"
            ),
            Quantity(
                "chlorine_dioxide",
                "dimensionless",
                "chlorine dioxide (ClO2) concentration",
                "positive",
            ),
        )
        self.inputs = (
            Quantity("feed_rate", "dimensionless rate", "commanded reactant feed rate"),
        )
        self.hard, self.easy = ("iodide",), ("iodide", "chlorine_dioxide")
        self.nominal, self.delta, self.scale = (5.0,), (1.5,), 1.0
        self.shift_keys = ("iodide",)
        self.named_context = (
            "a continuously fed chlorine dioxide-iodine-malonic acid reaction"
        )
        self.clause_named = (
            "an inhibitory pathway through which the chlorine dioxide level, which "
            "itself "
            "responds to iodide, removes iodide",
        )
        self.clause_anonymous = (
            "an inhibitory pathway through which an internal quantity that itself "
            "responds "
            "to v01 removes v01",
        )
        self.provenance = {
            "source": f"ODEBench entry 42 ({STROGATZ}, p. 260)",
            "original": (
                "c_0 - x_0 - c_1*x_0*x_1/(1+x_0^2) | c_2*x_0*(1 - x_1/(1+x_0^2)); c = "
                "(8.9, 4.0, 1.4)"
            ),
            "changes": [
                "feed c_0 becomes the commanded input; nominal 8.9 -> 5 (8.9 lies "
                "beyond "
                "the "
                "Hopf bifurcation at about 7.7 for c_2 = 1.4)",
            ],
        }
        self.canonical_text = (
            "dI/dt = f(t) - I - 4 I C/(1 + I^2)",
            "dC/dt = 1.4 (I - I C/(1 + I^2))",
        )
        self.changed_text = (
            "reaction flux I C/(1 + I^2) multiplied in both balances by "
            "1 + 0.35 tanh^3((C - 2)/0.4)"
        )

    def flux(self, x, law):
        r = x[0] * x[1] / (1 + x[0] ** 2)
        return r * modulator(x[1], 2.0, 0.4) if law == "changed" else r

    def rhs(self, x, u, law):
        r = self.flux(x, law)
        return np.array([u[0] - x[0] - 4 * r, 1.4 * (x[0] - r)])

    def equilibrium(self, u, law):
        i = float(u[0]) / 5.0
        if i <= 0:
            return None
        if law == "canonical":
            return np.array([i, 1 + i * i])
        c = _root(lambda y: y * modulator(y, 2.0, 0.4) - (1 + i * i), 1e-9, 50.0)
        return np.array([i, c])

    def expressions(self, law):
        r = "iodide*chlorine_dioxide/(1 + iodide**2)"
        if law == "changed":
            r = f"{r}*{modulator_text('chlorine_dioxide', 2.0, 0.4)}"
        return {
            "iodide": f"feed_rate - iodide - 4*{r}",
            "chlorine_dioxide": f"1.4*(iodide - {r})",
        }


# --------------------------------------------------------------------------- A3
@dataclass
class Josephson(System):
    damping: float = 0.64
    harmonic: float = 0.3

    def __post_init__(self):
        self.key, self.title, self.field_name = (
            "A3",
            "Josephson junction",
            "physics / electronics",
        )
        self.states = (
            Quantity(
                "phase", "rad", "superconducting phase difference across the junction"
            ),
            Quantity("voltage", "normalized voltage", "junction voltage"),
        )
        self.inputs = (
            Quantity(
                "bias_current", "normalized current (I/I_c)", "commanded bias current"
            ),
        )
        self.hard, self.easy = ("voltage",), ("voltage", "phase")
        self.nominal, self.delta, self.scale = (0.3,), (0.3,), 1.0
        self.shift_keys = ("voltage",)
        self.shift_absolute = {"voltage": 1.0}
        self.named_context = "a resistively and capacitively shunted Josephson junction"
        self.clause_named = (
            "a restoring (supercurrent) pathway through which the junction's "
            "accumulated "
            "phase opposes the bias current's effect on the voltage",
        )
        self.clause_anonymous = (
            "a restoring pathway through which an accumulated internal quantity "
            "opposes "
            "the effect of input u01 on v01",
        )
        self.provenance = {
            "source": f"ODEBench entry 43 ({STROGATZ}, p. 269)",
            "original": "x_1 | c_0 - sin(x_0) - c_1*x_1; c = (1.67, 0.64)",
            "changes": [
                "drive c_0 becomes the commanded input; nominal 1.67 -> 0.3 (above 1 "
                "there "
                "is "
                "no equilibrium and the phase runs away)",
                "renamed from pendulum to junction variables; the voltage is measured",
            ],
        }
        self.canonical_text = (
            "dphi/dt = v",
            "dv/dt = I(t) - sin(phi) - 0.64 v",
        )
        self.changed_text = (
            "skewed current-phase relation sin(phi) + 0.3 sin(2 phi) (periodic in phi; "
            "the "
            "hidden equilibrium phase moves, the observed voltage start does not)"
        )

    def supercurrent(self, phi, law):
        s = np.sin(phi)
        return s + self.harmonic * np.sin(2 * phi) if law == "changed" else s

    def rhs(self, x, u, law):
        return np.array(
            [x[1], u[0] - self.supercurrent(x[0], law) - self.damping * x[1]]
        )

    def critical_phase(self, law) -> float:
        if law == "canonical":
            return pi / 2
        b = self.harmonic
        c = (-1 + sqrt(1 + 32 * b * b)) / (8 * b)  # cos(phi) at d/dphi = 0
        return float(np.arccos(c))

    def equilibrium(self, u, law):
        current = float(u[0])
        top = self.critical_phase(law)
        if abs(current) >= float(self.supercurrent(top, law)):
            return None
        if law == "canonical":
            return np.array([asin(current), 0.0])
        phi = _root(lambda p: float(self.supercurrent(p, law)) - current, -top, top)
        return np.array([phi, 0.0])

    def valid(self, x):
        prep = self.preparation("canonical")[0]
        slip = _per_event(np.abs(x[0] - prep) < pi)  # no phase slip
        return super().valid(x) & slip

    def expressions(self, law):
        s = "(sin(phase) + 0.3*sin(2*phase))" if law == "changed" else "sin(phase)"
        return {"phase": "voltage", "voltage": f"bias_current - {s} - 0.64*voltage"}


# --------------------------------------------------------------------------- A4
@dataclass
class Respiration(System):
    def __post_init__(self):
        self.key, self.title, self.field_name = (
            "A4",
            "bacterial respiration",
            "microbiology",
        )
        self.states = (
            Quantity("nutrient", "dimensionless", "nutrient concentration", "positive"),
            Quantity(
                "oxygen", "dimensionless", "dissolved oxygen concentration", "positive"
            ),
        )
        self.inputs = (
            Quantity(
                "nutrient_supply",
                "dimensionless rate",
                "commanded nutrient supply rate",
            ),
        )
        self.hard, self.easy = ("nutrient",), ("nutrient", "oxygen")
        self.nominal, self.delta, self.scale = (30.0,), (5.0,), 2.0
        self.shift_keys = ("nutrient",)
        self.named_context = "a bacterial culture with nutrient and oxygen supply"
        self.clause_named = (
            "a respiration pathway through which nutrient consumption depends on the "
            "oxygen "
            "level, which that consumption depletes",
        )
        self.clause_anonymous = (
            "a consumption pathway through which the removal of v01 depends on an "
            "internal "
            "quantity that this removal depletes",
        )
        self.provenance = {
            "source": f"ODEBench entry 48 ({STROGATZ}, p. 293)",
            "original": (
                "c_0 - x_0 - x_0*x_1/(1+c_1*x_0^2) | c_2 - x_0*x_1/(1+c_1*x_0^2); c = "
                "(18.3, 0.48, 11.23)"
            ),
            "changes": [
                "supply c_0 becomes the commanded input; nominal 18.3 -> 30 (18.3 "
                "oscillates; "
                "the Hopf bifurcation lies between 18.3 and 22.9)",
                "time scale 2 per template unit (horizon 120)",
            ],
        }
        self.canonical_text = (
            "dN/dt = s(t) - N - N O/(1 + 0.48 N^2)",
            "dO/dt = 11.23 - N O/(1 + 0.48 N^2)",
        )
        self.changed_text = (
            "respiration flux N O/(1 + 0.48 N^2) multiplied in both balances by "
            "1 + 0.35 tanh^3((O - O*)/(0.2 O*)), O* the nominal equilibrium oxygen"
        )

    @cached_property
    def center(self) -> float:
        n = 30.0 - 11.23
        return 11.23 * (1 + 0.48 * n * n) / n

    def flux(self, x, law):
        r = x[0] * x[1] / (1 + 0.48 * x[0] ** 2)
        return (
            r * modulator(x[1], self.center, 0.2 * self.center)
            if law == "changed"
            else r
        )

    def rhs(self, x, u, law):
        r = self.flux(x, law)
        return np.array([u[0] - x[0] - r, 11.23 - r])

    def equilibrium(self, u, law):
        n = float(u[0]) - 11.23
        if n <= 0:
            return None
        if law == "canonical":
            return np.array([n, 11.23 * (1 + 0.48 * n * n) / n])
        c = self.center
        o = _root(
            lambda y: n * y * modulator(y, c, 0.2 * c) / (1 + 0.48 * n * n) - 11.23,
            1e-9,
            1e4,
        )
        return np.array([n, o])

    def expressions(self, law):
        r = "nutrient*oxygen/(1 + 0.48*nutrient**2)"
        if law == "changed":
            r += "*" + modulator_text("oxygen", self.center, 0.2 * self.center)
        return {
            "nutrient": f"nutrient_supply - nutrient - {r}",
            "oxygen": f"11.23 - {r}",
        }


# --------------------------------------------------------------------------- A5
@dataclass
class Schnackenberg(System):
    def __post_init__(self):
        self.key, self.title, self.field_name = (
            "A5",
            "Schnackenberg reaction",
            "chemistry",
        )
        self.states = (
            Quantity("X", "dimensionless", "concentration of species X", "positive"),
            Quantity("Y", "dimensionless", "concentration of species Y", "positive"),
        )
        self.inputs = (
            Quantity("Y_supply", "dimensionless rate", "commanded supply rate of Y"),
        )
        self.hard, self.easy = ("X",), ("X", "Y")
        self.nominal, self.delta, self.scale = (1.43,), (0.5,), 1.0
        self.shift_keys = ("X",)
        self.named_context = "an open trimolecular reaction with a constant source of X"
        self.clause_named = (
            "a causal pathway through which the supply of Y contributes to X through "
            "an "
            "internal Y pool that evolves over time",
        )
        self.clause_anonymous = (
            "a causal pathway through which input u01 contributes to v01 through an "
            "internal pool that evolves over time",
        )
        self.provenance = {
            "source": f"ODEBench entry 50 ({STROGATZ}, p. 296)",
            "original": "c_0 - x_0 + x_0^2*x_1 | c_1 - x_0^2*x_1; c = (0.24, 1.43)",
            "changes": ["supply c_1 becomes the commanded input; constants unchanged"],
        }
        self.canonical_text = ("dX/dt = 0.24 - X + X^2 Y", "dY/dt = b(t) - X^2 Y")
        self.changed_text = (
            "conversion X^2 Y multiplied in both balances by "
            "1 + 0.35 tanh^3((Y - Y*)/(0.2 Y*)), Y* = 1.43/1.67^2"
        )

    @cached_property
    def center(self) -> float:
        return 1.43 / 1.67**2

    def flux(self, x, law):
        j = x[0] ** 2 * x[1]
        return (
            j * modulator(x[1], self.center, 0.2 * self.center)
            if law == "changed"
            else j
        )

    def rhs(self, x, u, law):
        j = self.flux(x, law)
        return np.array([0.24 - x[0] + j, u[0] - j])

    def equilibrium(self, u, law):
        b = float(u[0])
        if b <= 0:
            return None
        xs = 0.24 + b
        if law == "canonical":
            return np.array([xs, b / xs**2])
        c = self.center
        y = _root(lambda v: xs * xs * v * modulator(v, c, 0.2 * c) - b, 1e-9, 50.0)
        return np.array([xs, y])

    def expressions(self, law):
        j = "X**2*Y"
        if law == "changed":
            j += "*" + modulator_text("Y", self.center, 0.2 * self.center)
        return {"X": f"0.24 - X + {j}", "Y": f"Y_supply - {j}"}


# --------------------------------------------------------------------------- A6
@dataclass
class Laser(System):
    gain: float = 1.0
    loss: float = 1.0
    decay: float = 0.2

    def __post_init__(self):
        self.key, self.title, self.field_name = "A6", "two-state laser", "optics"
        self.states = (
            Quantity(
                "photon_number", "dimensionless", "number of laser photons", "positive"
            ),
            Quantity(
                "inversion",
                "dimensionless",
                "number of excited atoms (population inversion)",
                "positive",
            ),
        )
        self.inputs = (
            Quantity("pump_rate", "dimensionless rate", "commanded pump rate"),
        )
        self.hard, self.easy = ("photon_number",), ("photon_number", "inversion")
        self.nominal, self.delta, self.scale = (1.0,), (0.4,), 1.0
        self.shift_keys = ("photon_number",)
        self.named_context = "a pumped laser operated above threshold"
        self.clause_named = (
            "a gain pathway through which pumping raises the excited-atom population "
            "that "
            "amplifies the photon number",
        )
        self.clause_anonymous = (
            "a gain pathway through which input u01 raises an internal quantity that "
            "amplifies v01",
        )
        self.provenance = {
            "source": (
                f"{STROGATZ}, Section 3.3 (p. 55), unreduced form of ODEBench entry 12"
            ),
            "original": (
                "ODEBench 12 is the one-state reduction c_0*x_0 - c_1*x_0^2; c = (1.8, "
                "0.1107)"
            ),
            "changes": [
                (
                    "synthetic two-state reconstruction: dn/dt = G n N - k n, dN/dt = "
                    "p - G n N - f N"
                ),
                "chosen parameters G = 1, k = 1, f = 0.2 (threshold pump 0.2); "
                "ODEBench "
                "gives only "
                "the reduced constants",
                "pump p is the commanded input; nominal 1.0, above threshold",
            ],
        }
        self.canonical_text = (
            "dn/dt = G n N - k n",
            "dN/dt = p(t) - G n N - f N,  G = k = 1, f = 0.2",
        )
        self.changed_text = (
            "gain flux G n N multiplied in both balances by "
            "1 + 0.35 tanh^3((N - 1)/0.2)"
        )

    def flux(self, x, law):
        j = self.gain * x[0] * x[1]
        return j * modulator(x[1], 1.0, 0.2) if law == "changed" else j

    def rhs(self, x, u, law):
        j = self.flux(x, law)
        return np.array([j - self.loss * x[0], u[0] - j - self.decay * x[1]])

    def equilibrium(self, u, law):
        p = float(u[0])
        if p <= self.decay * self.loss / self.gain:
            return None  # positive branch exists only above threshold
        n_inv = self.loss / self.gain  # also the changed law's root: modulator(1) = 1
        return np.array([(p - self.decay * n_inv) / (self.gain * n_inv), n_inv])

    def expressions(self, law):
        j = "photon_number*inversion"
        if law == "changed":
            j += "*" + modulator_text("inversion", 1.0, 0.2)
        return {
            "photon_number": f"{j} - photon_number",
            "inversion": f"pump_rate - {j} - 0.2*inversion",
        }


# --------------------------------------------------------------------------- A7
@dataclass
class Rivalry(System):
    antagonism: float = 0.89
    adaptation: float = 3.0
    rate: float = 0.1

    def __post_init__(self):
        self.key, self.title, self.field_name = (
            "A7",
            "binocular rivalry with adaptation",
            "neuroscience",
        )
        self.states = (
            Quantity(
                "left_percept",
                "activity (0-1)",
                "perceptual dominance of the left-eye stimulus",
                "positive",
            ),
            Quantity(
                "left_adaptation",
                "activity (0-1)",
                "adaptation of the left-eye percept",
                "positive",
            ),
            Quantity(
                "right_percept",
                "activity (0-1)",
                "perceptual dominance of the right-eye stimulus",
                "positive",
            ),
            Quantity(
                "right_adaptation",
                "activity (0-1)",
                "adaptation of the right-eye percept",
                "positive",
            ),
        )
        self.inputs = (
            Quantity(
                "left_stimulus",
                "stimulus strength",
                "commanded left-eye stimulus strength",
            ),
            Quantity(
                "right_stimulus",
                "stimulus strength",
                "commanded right-eye stimulus strength",
            ),
        )
        self.hard = ("left_percept", "right_percept")
        self.easy = (
            "left_percept",
            "right_percept",
            "left_adaptation",
            "right_adaptation",
        )
        self.nominal, self.delta, self.scale = (1.4, 1.4), (0.6, 0.6), 1.0
        self.shift_keys = ("left_percept", "right_percept")
        self.named_context = (
            "binocular rivalry between two stimuli presented to the two eyes"
        )
        self.clause_named = (
            "an adaptation mechanism through which sustained perception of one "
            "stimulus "
            "weakens that perception",
            "mutual inhibition between the two percepts",
        )
        self.clause_anonymous = (
            "an adaptation mechanism through which a sustained level of v01 weakens "
            "v01, "
            "and "
            "likewise for v02",
            "mutual inhibition between v01 and v02",
        )
        self.provenance = {
            "source": f"ODEBench entry 62 ({STROGATZ}, p. 295)",
            "original": (
                "-x_0 + 1/(1+exp(c_0*x_2 + c_1*x_1 - c_2)) | c_3*(x_0 - x_1) | ...; c "
                "= (0.89, 0.4, 1.4, 1.0)"
            ),
            "changes": [
                (
                    "stimulus c_2 split into commanded left and right stimuli, nominal "
                    "1.4 each"
                ),
                (
                    "adaptation influence c_1: 0.4 -> 3 and adaptation rate c_3: "
                    "1.0 -> 0.1 (at the published values adaptation is as fast as "
                    "perception and too weak to see)"
                ),
            ],
        }
        self.canonical_text = (
            "dE_L/dt = -E_L + 1/(1 + exp(0.89 E_R + 3 A_L - s_L(t)))",
            "dA_L/dt = 0.1 (E_L - A_L);  same for the right eye",
        )
        self.changed_text = (
            "adaptation rate multiplied by 1 + 0.35 tanh^3((E - E*)/(0.2 E*)) for each "
            "eye, "
            "E* the symmetric nominal equilibrium"
        )

    @staticmethod
    def _sig(z):
        return 1.0 / (1.0 + np.exp(z))

    @cached_property
    def center(self) -> float:
        s = self.nominal[0]
        k = self.antagonism + self.adaptation
        return _root(lambda e: e - 1.0 / (1.0 + np.exp(k * e - s)), 0.0, 1.0)

    def rhs(self, x, u, law):
        el, al, er, ar = x
        g = (
            (lambda e: modulator(e, self.center, 0.2 * self.center))
            if law == "changed"
            else (lambda e: 1.0)
        )
        return np.array(
            [
                -el + self._sig(self.antagonism * er + self.adaptation * al - u[0]),
                self.rate * (el - al) * g(el),
                -er + self._sig(self.antagonism * el + self.adaptation * ar - u[1]),
                self.rate * (er - ar) * g(er),
            ]
        )

    def equilibrium(self, u, law):
        """At rest adaptation equals perception; solve two nested monotone scalar roots.

        For fixed right percept the left equation is strictly increasing in the left
        percept, and the composed right equation is strictly increasing in the right
        percept, so the root is unique on (0, 1).
        """
        s_l, s_r = (float(v) for v in u)
        k, c = self.antagonism, self.adaptation

        def left(er):
            return _root(
                lambda el: el - 1.0 / (1.0 + np.exp(k * er + c * el - s_l)), 0.0, 1.0
            )

        er = _root(
            lambda e: e - 1.0 / (1.0 + np.exp(k * left(e) + c * e - s_r)), 0.0, 1.0
        )
        el = left(er)
        return np.array([el, el, er, er])  # adaptation equals perception at rest

    def expressions(self, law):
        def g(e):
            return (
                "*" + modulator_text(e, self.center, 0.2 * self.center)
                if law == "changed"
                else ""
            )

        return {
            "left_percept": (
                "-left_percept + 1/(1 + exp(0.89*right_percept + 3*left_adaptation - "
                "left_stimulus))"
            ),
            "left_adaptation": "0.1*(left_percept - left_adaptation)"
            + g("left_percept"),
            "right_percept": (
                "-right_percept + 1/(1 + exp(0.89*left_percept + 3*right_adaptation - "
                "right_stimulus))"
            ),
            "right_adaptation": "0.1*(right_percept - right_adaptation)"
            + g("right_percept"),
        }


# --------------------------------------------------------------------------- A8
@dataclass
class Seir(System):
    transmission: float = 0.45
    incubation: float = 0.47
    recovery: float = 0.3
    behaviour_scale: float = 0.05
    seed: tuple[float, float, float, float] = (0.995, 0.002, 0.002, 0.001)

    def __post_init__(self):
        self.key, self.title, self.field_name = (
            "A8",
            "SEIR epidemic under a contact policy",
            "epidemiology",
        )
        self.states = (
            Quantity(
                "susceptible_fraction",
                "fraction of population",
                "susceptible fraction",
                "nonnegative",
            ),
            Quantity(
                "exposed_fraction",
                "fraction of population",
                "exposed (infected, not yet infectious) fraction",
                "nonnegative",
            ),
            Quantity(
                "infectious_fraction",
                "fraction of population",
                "infectious fraction",
                "nonnegative",
            ),
            Quantity(
                "recovered_fraction",
                "fraction of population",
                "recovered fraction",
                "nonnegative",
            ),
        )
        self.inputs = (
            Quantity(
                "contact_level",
                "relative contact rate",
                "commanded contact level (1 = baseline)",
            ),
        )
        self.hard, self.easy = (
            ("infectious_fraction",),
            ("infectious_fraction", "exposed_fraction"),
        )
        self.nominal, self.delta, self.scale = (1.0,), (0.5,), 2.5
        self.time_unit = "days"
        self.shift_keys = ()
        self.equilibrium_preparation = False
        self.named_context = (
            "an epidemic in a closed population under a time-varying contact policy"
        )
        self.clause_named = (
            "a latency mechanism through which transmission, scaled by the contact "
            "level, "
            "enters the infectious population only after an incubation stage, with "
            "transmission declining as susceptibles are depleted",
        )
        self.clause_anonymous = (
            "a latency mechanism through which a flow scaled by input u01 enters v01 "
            "only "
            "after an internal intermediate stage, with that flow declining as an "
            "internal "
            "source is depleted",
        )
        self.provenance = {
            "source": (
                "ODEBench entry 63 (SEIR model; ODEBench cites "
                "de.wikipedia.org/wiki/SEIR-Modell)"
            ),
            "original": (
                "-c_1*x_0*x_2 | c_1*x_0*x_2 - c_0*x_1 | c_0*x_1 - c_2*x_2 | c_2*x_2; c "
                "= (0.47, 0.28, 0.3)"
            ),
            "changes": [
                (
                    "transmission c_1: 0.28 -> 0.45 (0.28 gives R0 = 0.93, so the "
                    "epidemic only decays; 0.45 gives R0 = 1.5 and keeps the "
                    "transient active across the horizon)"
                ),
                "commanded contact level multiplies transmission; nominal 1",
                (
                    "fixed normalized seed (0.995, 0.002, 0.002, 0.001) in every "
                    "event; "
                    "no start shifts"
                ),
                "time unit day, 2.5 days per template unit (horizon 150 days)",
            ],
        }
        self.canonical_text = (
            "dS/dt = -k(t) b S I,  dE/dt = k(t) b S I - s E",
            "dI/dt = s E - g I,  dR/dt = g I;  b = 0.45, s = 0.47, g = 0.3",
        )
        self.changed_text = "behavioural feedback: transmission divided by 1 + I/0.05"

    def force(self, x, u, law):
        t = u[0] * self.transmission * x[0] * x[2]
        return t / (1.0 + x[2] / self.behaviour_scale) if law == "changed" else t

    def rhs(self, x, u, law):
        t = self.force(x, u, law)
        return np.array(
            [
                -t,
                t - self.incubation * x[1],
                self.incubation * x[1] - self.recovery * x[2],
                self.recovery * x[2],
            ]
        )

    def preparation(self, law):
        return np.array(self.seed, dtype=float)

    def valid(self, x):
        conserved = _per_event(np.abs(x.sum(axis=0) - 1.0) < 1e-9)
        return super().valid(x) & conserved

    def expressions(self, law):
        t = "contact_level*0.45*susceptible_fraction*infectious_fraction"
        if law == "changed":
            t = f"{t}/(1 + infectious_fraction/0.05)"
        return {
            "susceptible_fraction": f"-{t}",
            "exposed_fraction": f"{t} - 0.47*exposed_fraction",
            "infectious_fraction": "0.47*exposed_fraction - 0.3*infectious_fraction",
            "recovered_fraction": "0.3*infectious_fraction",
        }


# --------------------------------------------------------------------- chemotaxis
@dataclass
class Chemotaxis(System):
    cooperativity: float = 6.0
    methyl_energy: float = 2.0
    offset: float = 1.0
    k_inactive: float = 18.2
    k_active: float = 18.2 / 0.0062
    v_r: float = 0.010
    v_b: float = 0.013
    k_r: float = 0.32
    k_b: float = 0.30
    width: float = 0.5

    def __post_init__(self):
        self.key, self.title, self.field_name = (
            "chemotaxis",
            "bacterial chemotaxis adaptation",
            "systems biology",
        )
        self.states = (
            Quantity(
                "methylation_level",
                "methyl groups per receptor",
                "mean receptor methylation level",
                "nonnegative",
            ),
        )
        self.inputs = (
            Quantity("attractant", "uM", "commanded attractant (MeAsp) concentration"),
        )
        self.hard, self.easy = (
            ("kinase_activity",),
            ("kinase_activity", "methylation_level"),
        )
        self.nominal, self.delta, self.scale = (0.0,), (1.0,), 1.0
        self.time_unit = "seconds"
        self.shift_keys = ()
        self.named_context = (
            "Escherichia coli chemoreceptor signalling measured by a FRET "
            "kinase-activity reporter"
        )
        self.clause_named = (
            "an adaptation mechanism through which a sustained change in attractant "
            "concentration is gradually compensated by an internal state that evolves "
            "over "
            "time, so that activity returns toward its pre-stimulus level",
        )
        self.clause_anonymous = (
            "an adaptation mechanism through which a sustained change in input u01 is "
            "gradually compensated by an internal state that evolves over time, so "
            "that "
            "v01 "
            "returns toward its pre-stimulus level",
        )
        self.provenance = {
            "source": (
                "Tu, Shimizu & Berg, PNAS 105:14855 (2008) activity model; Shimizu, Tu "
                "& Berg, "
                "Mol. Syst. Biol. 6:382 (2010) methylation kinetics at 22 C"
            ),
            "original": (
                "a = 1/(1+exp(F)), F = N[alpha(m0 - m) + ln((1+L/K_I)/(1+L/K_A))]; "
                "Michaelis-Menten "
                "methylation"
            ),
            "changes": [
                (
                    "N = 6, alpha = 2, m0 = 1 (2008 convention), K_I = 18.2 uM, K_A = "
                    "K_I/0.0062"
                ),
                "V_R = 0.010, V_B = 0.013 s^-1, K_R = 0.32, K_B = 0.30; the 2010 "
                "piecewise "
                "V_B "
                "enhancement above a = 0.74 is omitted",
                "every event starts adapted to zero attractant",
            ],
        }
        self.canonical_text = (
            "a = 1/(1 + exp(6 [2 (1 - m) + ln((1 + L/18.2)/(1 + L/2935.48))]))",
            "dm/dt = 0.010 (1 - a)/(1 - a + 0.32) - 0.013 a/(a + 0.30)",
        )
        self.changed_text = (
            "imprecise adaptation: demethylation rate V_B multiplied by "
            "1 + 0.35 tanh^3((m - m*)/0.5), m* the adapted level at zero attractant"
        )

    def extra_outputs(self):
        return (
            Quantity(
                "kinase_activity",
                "fraction of active receptor complexes",
                "CheA kinase activity (FRET readout)",
                "positive",
            ),
        )

    def activity(self, m, attractant):
        free = self.cooperativity * (
            self.methyl_energy * (self.offset - m)
            + np.log(
                (1 + attractant / self.k_inactive) / (1 + attractant / self.k_active)
            )
        )
        return 1.0 / (1.0 + np.exp(free))

    def _rate(self, m, attractant, law, center):
        a = self.activity(m, attractant)
        vb = self.v_b * (modulator(m, center, self.width) if law == "changed" else 1.0)
        return self.v_r * (1 - a) / (1 - a + self.k_r) - vb * a / (a + self.k_b)

    @cached_property
    def center(self) -> float:
        return _root(lambda m: self._rate(m, 0.0, "canonical", 0.0), -2.0, 8.0)

    def rhs(self, x, u, law):
        return np.array([self._rate(x[0], u[0], law, self.center)])

    def output_values(self, x, u):
        return {"kinase_activity": self.activity(x[0], u[0]), "methylation_level": x[0]}

    def equilibrium(self, u, law):
        c = self.center
        return np.array(
            [_root(lambda m: self._rate(m, float(u[0]), law, c), -2.0, 8.0)]
        )

    def valid(self, x):
        return _per_event(np.all(np.isfinite(x) & (x >= 0) & (x <= 4), axis=0))

    def expressions(self, law):
        a = self.output_expressions()["kinase_activity"]
        vb = "0.013" + (
            "*" + modulator_text("methylation_level", self.center, self.width)
            if law == "changed"
            else ""
        )
        return {
            "methylation_level": (
                f"0.01*(1 - {a})/(1 - {a} + 0.32) - {vb}*{a}/({a} + 0.3)"
            )
        }

    def output_expressions(self):
        a = (
            "(1/(1 + exp(6*(2*(1 - methylation_level) + "
            f"log((1 + attractant/18.2)/(1 + attractant/{self.k_active!r}))))))"
        )
        return {"kinase_activity": a, "methylation_level": "methylation_level"}


SYSTEMS: dict[str, System] = {
    s.key: s
    for s in (
        Glycolysis(),
        Cima(),
        Josephson(),
        Respiration(),
        Schnackenberg(),
        Laser(),
        Rivalry(),
        Seir(),
        Chemotaxis(),
    )
}
