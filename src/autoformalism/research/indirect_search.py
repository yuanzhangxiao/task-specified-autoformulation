"""Protected local refits after removing an input shortcut."""

from __future__ import annotations

from copy import copy
from math import log

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import area_bound, decay_refit, fit_protection
from autoformalism.research.feature_refit import _square
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.response_area import Area
from autoformalism.research.revision_search import PAIR_WEIGHT
from autoformalism.research.training_route_refit import windows

BUDGET = 120


def coordinates(edit: dict, timing: dict) -> list[tuple[str, list[str]]]:
    """Release the regulated loss, then its receiving equation and dose response.

    The receiving equation can adjust only its private parameters. Keep the
    loss multiplier fixed when releasing the rest of that equation to avoid a
    redundant offset and gain combination with a constant supplied baseline.
    """
    stock = edit["downstream"]
    f = edit["spec"]["formula"]
    parser = RestrictedParser()
    params = set(f["parameters"])
    private = set(parser.parse(f["equations"][stock], location=stock).symbols) & params
    for kind in ("equations", "initializers"):
        for name, expr in f[kind].items():
            if kind == "initializers" or name != stock:
                private.difference_update(parser.parse(expr, location=name).symbols)
    path = {edit["readout_gain"], edit["rate_parameter"]}
    transfer = edit["loss_gain"]
    balance = path | (private - {transfer})
    response = set(timing["target_gains"]) | {timing["rate_parameter"]}
    if not (path | response | {transfer}) <= params:
        raise ValueError("Inconsistent route parameters")
    blocks = [("disposal", sorted(path | {transfer}))]
    if balance != path:
        blocks.append(("downstream", sorted(balance)))
    blocks.append(("joint", sorted(balance | response)))
    return blocks


class RouteSearch(fit_protection.ProtectedSearch):
    """Keep the intervention contrasts and the strictest previous event limits."""

    # A frozen output can already lie on the parent's internal 1e-5 margin.
    # Reserve less on this pass so roundoff there cannot block every step.
    # The actual acceptance limits used on replay are unchanged.
    contrast_reserve = 5e-6

    def __init__(
        self, engine, active, anchors, pairs, budget=BUDGET, *, area: Area | None = None
    ):
        self.area = area
        local = copy(engine)
        selected = np.array([k in active for k in local.keys])
        if selected.sum() != len(active) or not np.all(local.free[selected]):
            raise ValueError("Unknown or frozen route coordinate")
        local.free = selected
        # The last anchor is the timing trial. Use the pruned vector as the
        # optimizer origin and keep all limits independent of that origin.
        before = anchors[-1] | {
            "fit": {"parameters": local.formula["parameters"]},
            "points": [],
        }
        super().__init__(local, before, [], budget)
        self.pairs = [
            windows(local, {"target": p["target"], "pairs": [p]})[0] for p in pairs
        ]
        for anchor in anchors:
            limits = fit_protection.limits(anchor)
            caps = [
                *[
                    limits["events"][r.trajectory_id][n]
                    for n in local.names
                    for r in local.rows
                ],
                *[limits["per_target"][n] for n in local.names],
                limits["nmse"],
            ]
            self.caps = np.minimum(
                self.caps, np.asarray(caps) + fit_protection.ROUND_OFF / 2
            )
            event = [limits["total_by_event"][r.trajectory_id] for r in local.rows]
            self.budgets = np.minimum(
                self.budgets, np.array(event) + fit_protection.ROUND_OFF / 2
            )
        # A bounded local test. Rate parameters use log coordinates, the
        # positive magnitudes retain their original sign branch.
        self.lo.fill(-3.0)
        self.hi.fill(3.0)

    def additional_guards(self, errors: np.ndarray) -> tuple[np.ndarray, ...]:
        """Integrate the same linear functional on residuals and tangents."""
        if self.area is None:
            return ()
        a = self.area
        diff = errors[a.channel, a.on] - errors[a.channel, a.off]
        return (a.slacks(diff * self.e.scale[a.channel]),)

    def restrict(self, edit: dict, timing: dict, *, diagnostic: bool = False) -> None:
        """Cap both rate changes at a factor of four around the retained fit."""
        for i, name in enumerate(self.names):
            if name in {edit["rate_parameter"], timing["rate_parameter"]}:
                self.lo[i], self.hi[i] = -log(4) / self.units[i], log(4) / self.units[i]
            if name in {edit["readout_gain"], edit["loss_gain"]}:
                z = self.origin[self.active[i]] / self.units[i]
                if z == 0:
                    raise ValueError("Inactive route")
                self.lo[i], self.hi[i] = sorted((-0.9 * z, 3 * z))
        if diagnostic or timing["rate_parameter"] not in self.names:
            # In diagnostic probes also retain a protected near miss.
            # Only the downstream response is soft during search. All
            # original hard thresholds still apply to independent replay.
            focus = [
                p[:4] for p in self.pairs if self.e.names[p[0]] == edit["downstream"]
            ]
            self.contrasts = tuple(p for p in self.contrasts if p not in focus)

    def residual(self, errors: np.ndarray) -> np.ndarray:
        """Equal mass on absolute forecasts and the protected paired response."""
        # The inherited loss assigns response terms one tenth the ordinary
        # weight. Scale the ordinary residuals to give both equal mass.
        values = super().residual(errors)
        values[: errors.shape[0] * errors.shape[1]] *= np.sqrt(PAIR_WEIGHT)
        # Common scaling improves the conditioning of SLSQP's initial step.
        return 10 * values


class AmplitudeSearch(RouteSearch):
    """Minimize the remaining downstream extremum mismatch under other guards."""

    def restrict(self, edit: dict, timing: dict) -> None:
        super().restrict(edit, timing, diagnostic=True)
        (self.stock,) = (
            p for p in self.pairs if self.e.names[p[0]] == edit["downstream"]
        )

    def residual(self, errors: np.ndarray) -> np.ndarray:
        ch, on, off, peak, _, magnitude = self.stock
        gap = errors[ch, on.start + peak] - errors[ch, off.start + peak]
        return gap[None, :] / magnitude

    def additional_guards(self, errors: np.ndarray) -> tuple[np.ndarray, ...]:
        # Restore the full waveform guard. Only the amplitude has become
        # an objective. All criteria, including amplitude, still apply on replay.
        ch, on, off, _, rms, _ = self.stock
        wave = (
            -_square(errors[ch, on] - errors[ch, off])
            / (rms * POLICY["max_relative_rmse"]) ** 2
        )
        wave[0] += 1 - self.contrast_reserve
        return (*super().additional_guards(errors), wave)


def rate_grid(
    engine,
    edit: dict,
    timing: dict,
    comparison: dict,
    anchors: list,
    *,
    area: Area | None = None,
) -> list[dict]:
    """Test both outputs at fixed times around the previous single-output optimum."""
    proposal = timing | {
        "parameters": edit["parameters"],
        "gains": timing["target_gains"],
    }
    origin = np.exp(-edit["parameters"][timing["rate_parameter"]])
    rows = []
    for j in range(-4, 5):
        tau = float(origin * 2 ** (j / 2))
        item = {"time_constant": tau}
        if area is not None:
            bound = area_bound.assess(engine, proposal, comparison, area, tau)
            if bound is not None:
                item["amplitude_bound"] = bound
                if bound["excluded"]:
                    rows.append(item | {"status": "excluded"})
                    continue
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                fit = decay_refit._fit_local(
                    engine, proposal, comparison, anchors, fixed_time=tau, area=area
                )
        except (
            ArithmeticError,
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            rows.append(item | {"status": "unresolved", "reason": str(exc)[:160]})
        else:
            rows.append(item | {"status": "fitted", **fit})
    return rows
