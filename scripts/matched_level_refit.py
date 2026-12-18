"""Compare ordinary training fits on one supplied fold complement.

The caller owns the locked input, checkpoint and process deadline. This module
does no file I/O and never requests omitted rows. A failed probe or refit does
not trigger another nomination.
"""

from __future__ import annotations

import numpy as np

from autoformalism.research import (
    conditional_edits,
    equation_scopes,
    fit_contrasts,
    fit_protection,
    guarded_fit,
    neutral_edits,
    response_shape,
)
from autoformalism.research import equation_sensitivity as es
from autoformalism.research import selective_admission as gate
from autoformalism.research.feature_refit import _square
from scripts import check_coupled_refits as audit
from scripts import coupled_refit as solver
from scripts import locked_sensitivities as reader
from scripts import screen_level_edits, screen_selective_edits, sensitivity_refit

ERRORS = (
    ArithmeticError,
    RuntimeError,
    ValueError,
    TimeoutError,
    np.linalg.LinAlgError,
)


def _allowance(key: str) -> float:
    if key.startswith("timing/"):
        return 0.0
    return 1e-11 if key.startswith("late/") else solver.EPS


def _errors(e, curves: list) -> np.ndarray:
    checked = fit_contrasts._checked_replay(e.rows, curves, e.scales)
    y = np.concatenate(
        [np.stack([r["predicted"][k] for k in e.names]) for r in checked], axis=1
    )
    return ((y - e.obs) / e.scale[:, None])[..., None]


class _Levels(fit_protection.ProtectedSearch):
    """Use the independent parent resolution and freeze all initializer keys."""

    def __init__(self, packet, budget, controls=()):
        e = reader.refit_feedback.engine_for(packet)
        e.set_resolution(2 * e.substeps)
        report = packet["report"]
        super().__init__(e, report, [], budget)
        scope = equation_scopes.describe(e.spec, packet["fit"], self.names)
        if scope["status"] != "ready":
            raise ValueError(scope["reason"])
        self.names = [n for n in self.names if n not in scope["initial"]]
        if not self.names:
            raise ValueError("No editable coordinates")
        self.active = np.array([e.keys.index(k) for k in self.names])
        self.units = np.maximum(0.1, abs(self.origin[self.active]))
        self.lo, self.hi = reader._bounds(e, packet, self.names, self.units)
        self.reference = _errors(e, packet["curves"])
        self.events = {
            r.trajectory_id: s for r, s in zip(e.rows, self.slices, strict=True)
        }
        self.focus, self.selected, _ = es.levels(self.reference, e.names, self.events)
        self.regions = [self.events[k] for k in self.selected]
        self.fn = self._objective
        self.windows = {}
        self.extrema = {}
        for r, s in zip(e.rows, self.slices, strict=True):
            t = np.asarray(r.time)
            late = s.start + np.flatnonzero(t >= t[-1] - (t[-1] - t[0]) / 5)
            for j, n in enumerate(e.names):
                suffix = f"{r.trajectory_id}/{n}"
                self.windows["level/" + suffix] = (j, slice(s.start + 1, s.stop))
                self.windows["late/" + suffix] = (j, late)
                for tag, fn in (("peak", np.argmax), ("dip", np.argmin)):
                    i = s.start + int(fn(r.targets[n]))
                    self.windows[tag + "/" + suffix] = (j, slice(i, i + 1))
                    self.extrema[f"height/{tag}/{suffix}"] = (j, s, i, fn)
        self.locked = self.losses(packet["curves"])
        self.ceilings = {
            k: min([self.locked[k], *[c["losses"][k] for c in controls]])
            + _allowance(k) / 2
            for k in (*self.windows, *self.extrema)
        }

    def _objective(self, errors):
        j = self.e.names.index(self.focus)
        return solver._mean_levels(errors[j : j + 1], self.regions)

    def additional_guards(self, errors):
        """Differentiate moving extrema at the first attaining predicted sample."""
        slacks = []

        def append(key, residual):
            cap = self.ceilings[key]
            v = -_square(residual)
            v[0] += cap
            slacks.append(v / max(cap, 1e-9))

        for key, (j, region) in self.windows.items():
            append(key, errors[j, region])
        for key, (j, s, i, fn) in self.extrema.items():
            y, sd = self.e.obs[j], self.e.scale[j]
            k = s.start + fn(y[s] + sd * errors[j, s, 0])
            height = errors[j, k].copy()
            height[0] += (y[k] - y[i]) / sd
            append(key, height)
        return tuple(slacks)

    def losses(self, curves: list) -> dict:
        """Also check actual extrema and discrete timing on a fresh replay."""
        err = _errors(self.e, curves)
        values = {
            key: float(_square(err[j, region])[0])
            for key, (j, region) in self.windows.items()
        }
        values["objective"] = float(_square(self._objective(err))[0])
        by_target = []
        for n, scale in self.e.scales.items():
            avg = np.mean([values[f"level/{k}/{n}"] for k in self.events])
            values[f"pooled/{n}"] = float(avg)
            by_target.append(avg)
            for curve in curves:
                t = np.asarray(curve["time"])
                y, p = (np.asarray(curve[k][n]) for k in ("observed", "predicted"))
                for tag, fn in (("peak", np.argmax), ("dip", np.argmin)):
                    suffix = f"{tag}/{curve['trajectory_id']}/{n}"
                    i, j = fn(y), fn(p)
                    values["height/" + suffix] = float(((p[j] - y[i]) / scale) ** 2)
                    if np.ptp(y) > 1e-8 * scale:
                        values["timing/" + suffix] = float(
                            ((t[i] - t[j]) / (t[-1] - t[0])) ** 2
                        )
        values["pooled"] = float(np.mean(by_target))
        return values


def _packet(packet: dict, edit=None) -> dict:
    """Bind the intervention-free lock to its complete training subset."""
    rows = packet["train"]
    if (
        packet["status"] != "ready"
        or packet["numerical_agreement"] is not True
        or set(packet.get("omitted", [])) & {r["trajectory_id"] for r in rows}
        or packet["contract"].get("balance")
        or packet["contract"].get("mode") in ("isolated", "transfer")
    ):
        raise ValueError("Expected an ordinary verified training subset")
    if edit:
        neutral_edits.verify(packet, edit)
        packet = packet | {"spec": edit["spec"]}
    e = reader.refit_feedback.engine_for(packet)
    params = edit["parameters"] if edit else packet["fit"]["parameters"]
    replay = e.replay({"parameters": params})
    if (
        not replay
        or replay[1]["curves"] != packet["curves"]
        or (not edit and replay[0] != packet["fit"])
        or (edit and (e.keys[-1] != edit["gain"] or not e.free[-1]))
    ):
        raise ValueError("Inconsistent neutral replay")
    report = audit.release.fit._describe(e, *replay)
    report["response_shape"] = response_shape.assess(report, packet["curves"])
    if report["reasons"] or report["response_shape"]["pairs"]:
        raise ValueError("Unverified parent or required paired intervention")
    return packet | {"fit": replay[0], "report": report}


def _screen(p: dict, result: dict):
    """Keep the level-only ranking, then check the single winning derivative."""
    search = _Levels(p, 20 + 4 * len(p["fit"]["parameters"]))
    try:
        errors = search.evaluate(np.zeros(len(search.names)), True)[0]
        gaps = sensitivity_refit.directional_gap(search, errors)
        if gaps is None or max(gaps[-2:]) > 1e-4:
            raise ValueError("Parent derivative unreliable")
    finally:
        result["screen_calls"] += search.calls
    edits = neutral_edits.menu(p, search.focus)
    lo, hi = np.r_[search.lo, -np.inf], np.r_[search.hi, np.inf]
    scores = []
    for edit in edits:
        result["screen_calls"] += 1
        try:
            slope = screen_level_edits._column(p, edit, search.e.names, search.e.rows)
            both = np.concatenate((errors, slope[..., None]), axis=2)
            _, _, metrics = es.levels(
                both,
                search.e.names,
                search.events,
                focus=search.focus,
                selected=search.selected,
            )
            score = conditional_edits.incremental(metrics, lo, hi)
        except ERRORS:
            score = {"status": "unresolved"}
        scores.append({"id": edit["id"]} | score)
    choice = conditional_edits.choose(scores)
    result["details"]["nomination"] = choice | {
        "screened": len(scores),
        "unresolved": sum(s["status"] == "unresolved" for s in scores),
        "parent_gaps": gaps,
    }
    if not choice["edit"]:
        return None
    selected = next(e for e in edits if e["id"] == choice["edit"])
    child = _packet(p, selected)
    check = _Levels(child, 5)
    try:
        base = check.evaluate(np.zeros(len(check.names)), True)[0]
        gaps = screen_selective_edits._gain_check(check, base)
        result["details"]["nomination"]["gain_gaps"] = gaps
        if check.names != [*search.names, selected["gain"]] or max(gaps) > 1e-4:
            raise ValueError("Unverified gain or different parent coordinates")
    finally:
        result["screen_calls"] += check.calls
    return child


def _arm(packet, search, result, key):
    """Charge both starts and separately verify every retained terminal."""
    e = reader.refit_feedback.engine_for(packet)
    ref = packet["report"]
    attempts, rows, fits = [], [], []
    result["details"][key] = attempts
    for i in (0, 1):
        search.calls = search.jacobians = 0
        search.best = None
        try:
            shot = solver.optimize(search, i)
        finally:
            result[key + "_calls"] += search.calls
        audit._validate(
            shot, search.names, search.limit, packet["fit"]["parameters"], i
        )
        attempt = {
            k: shot[k]
            for k in (
                "start",
                "budget",
                "calls",
                "stop",
                "jacobians",
                "terminal_matches",
            )
        }
        attempts.append(attempt)
        point = {"parameters": shot["parameters"]}
        replay = e.replay(point)
        if not replay:
            raise ValueError(f"Unresolved {key} replay")
        fit, pred = replay
        trial = audit.release.fit._describe(e, *replay)
        trial["response_shape"] = response_shape.assess(trial, pred["curves"])
        lost = audit.release._losses(ref, trial)
        lost += audit.release.guards.losses(e, ref, trial)
        lost += guarded_fit.check(e, fit["parameters"])["reasons"]
        losses = search.losses(pred["curves"])
        lost.extend(
            k for k, v in losses.items() if v > search.locked[k] + _allowance(k)
        )
        same = bool(
            np.isclose(losses["objective"], shot["objective"], rtol=1e-9, atol=1e-12)
        )
        attempt.update(
            objective=losses["objective"],
            pooled=losses["pooled"],
            violations=lost,
            mechanism=trial["reasons"],
            replayed=same,
        )
        rows.append(
            gate.Replay(
                start=i,
                budget=shot["budget"],
                calls=shot["calls"],
                initial={k: shot["initial"][k] for k in search.names},
                terminal_matches=shot["terminal_matches"],
                replayed=same,
                mechanism_ok=not trial["reasons"],
                guards_ok=not lost,
                confirmed=shot["success"],
                losses=losses,
            )
        )
        fits.append({"spec": packet["spec"], "fit": fit, "seed": packet["seed"]})
    best = min(range(2), key=lambda j: rows[j]["losses"]["objective"])
    return rows, fits[best]


def run(packet: dict, budget: int, on_control=None) -> dict:
    """Use the unchanged fit first. Without support, inherit the last safe fit."""
    result = {
        "control": None,
        "revision": None,
        "status": "keep_incumbent",
        "control_calls": 0,
        "revision_calls": 0,
        "screen_calls": 0,
        "details": {"reasons": []},
    }
    details = result["details"]
    try:
        if type(budget) is not int or budget < 2:
            raise ValueError("Invalid per-start budget")
        p = _packet(packet)
        search = _Levels(p, budget)
        lock = search.locked
        threshold = max(solver.EPS, es.RELATIVE_GAIN * lock["objective"])
        details.update(
            focus=search.focus,
            events=search.selected,
            objective=lock["objective"],
            pooled=lock["pooled"],
            threshold=threshold,
        )
        controls, candidate = _arm(p, search, result, "control")
        issues = gate._issues(controls, lock, "objective")
        gain = lock["objective"] - max(c["losses"]["objective"] for c in controls)
        details["control_gate"] = {
            "reasons": issues,
            "gain": gain,
            "deploy": not issues and gain > threshold,
        }
        if issues:
            details["reasons"] = issues
            return result
        if gain > threshold:
            result.update(control=candidate, status="control_supported")
    except ERRORS as err:
        details["reasons"] = [str(err)]
        return result
    finally:
        if on_control:
            on_control(result["control"], result["control_calls"])
    try:
        child = _screen(p, result)
        if child is None:
            details["reasons"] = [details["nomination"]["status"]]
            return result
        rows, candidate = _arm(
            child, _Levels(child, budget, controls), result, "revision"
        )
        decision = gate.decide(
            lock,
            controls,
            rows,
            objective="objective",
            minimum_gain=threshold,
            allowances={k: _allowance(k) for k in lock if k != "objective"},
        )
        details["reasons"] = decision["reasons"]
        details["revision_gate"] = {
            k: v for k, v in decision.items() if not k.startswith("margins")
        }
        if decision["status"] == "challenger_supported":
            result.update(revision=candidate, status="challenger_supported")
    except ERRORS as err:
        details["reasons"] = [str(err)]
    return result
