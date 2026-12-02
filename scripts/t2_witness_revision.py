"""Adapt the bounded, witness-directed revision grammar to the compact T2 ODE."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from autoformalism.research import witness_revision as rules
from scripts import t2_conditional_insulin_fit as base
from scripts import t2_peak_recovery_fit as recovery
from scripts import t2_saturating_meal_fit as shape
from scripts.t2_meal_shape_audit import (
    ABSOLUTE_INSULIN,
    PROMINENCE,
    RISE_FRACTION,
    TIMING_MIN,
)
from scripts.t2_paired_peak_scores import peak_pair

GAINS = {"meal": "i_meal", "glucose": "i_glucose"}
GRID = {"saturate": (0, 0.0625, 0.25, 1, 4, 16), "gate": (-1, -0.5, 0, 0.5, 1)}
GAIN_FACTORS = (0.5, 0.75, 1, 1.25, 1.5, 2)
LINEAR = {
    "id": "linear",
    "kind": "linear",
    "source": None,
    "modifier": None,
    "start_strength": 0.0,
    "start_gain": None,
}


def _edit(spec: dict):
    if spec["id"] == "linear":
        if (spec["kind"], spec["source"], spec["modifier"]) != ("linear", None, None):
            raise ValueError("Malformed linear candidate")
        return None
    edit = rules.Edit(spec["kind"], spec["source"], spec["modifier"])
    if (
        edit.key != spec["id"]
        or edit.source not in GAINS
        or (edit.kind == "gate" and edit.modifier not in GAINS)
    ):
        raise ValueError("Unregistered T2 edit")
    return edit


def _insulin(drives, f, ep, edit, strength):
    if edit is None:
        if strength != 0:
            raise ValueError("Linear equation requires zero shape coefficient")
    else:
        x = edit.apply({"meal": drives.meal, "glucose": drives.excess}, strength)
        drives = replace(drives, **{("meal" if edit.source == "meal" else "excess"): x})
    return drives.insulin(ep, f, "linear", 0.0)


def predict(ep: dict, row: dict, signal: str = "simulated", *, substeps=None) -> dict:
    """Apply the edit inside its original insulin drive and propagate to disposal."""
    base._validate(ep, signal)
    if signal == "measured" and not row["trajectory_id"].startswith("train_"):
        raise ValueError("Conditional diagnostics require a public training event")
    spec = ep.get("revision", LINEAR)
    edit = _edit(spec)
    if edit is None:
        if ep.get("strength", 0.0) != 0:
            raise ValueError("Linear equation requires zero shape coefficient")
        return base.predict(ep, row, signal, substeps=substeps)
    n = ep["reference"]["substeps"] if substeps is None else substeps
    f, gp = base._glucose(ep, [row], signal, n)
    drives = shape.Drives.prepare(ep, f, gp)
    ins = _insulin(drives, f, ep, edit, ep["strength"])
    stats, p = ep["reference"]["normalizers"], ep["parameters"]
    gm, gs = stats["Gp"]
    im, scale = stats["I"]
    um, us = stats["U"]
    action = shape.ode._lag(
        (ins - im) / scale, (f.i0 - im) / scale, np.exp(p["log_tau_action"]), f.dt
    )
    disposal = f.uii + np.maximum(
        0.0,
        um
        - stats["Uii"][0]
        + us
        * (
            p["d_offset"]
            + p["d_glucose"] * (gp - gm) / gs
            + p["d_tissue"] * f.gt
            + p["d_action"] * action
        ),
    )
    out = {
        k: y[0, ::n]
        for k, y in zip(shape.ode.TARGETS, (gp, ins, disposal), strict=True)
    }
    if any(np.any(y < -1e-10) or not np.isfinite(y).all() for y in out.values()):
        raise ValueError("Nonfinite or negative model forecast")
    return out


def _witness(t, obs, pred, start):
    return rules.peak_witness(
        t,
        obs,
        pred,
        onset=float(t[start]),
        prominence=PROMINENCE,
        timing=TIMING_MIN,
        height=max(ABSOLUTE_INSULIN, RISE_FRACTION * (max(obs) - obs[start])),
    )


def witness(row: dict, predicted_I) -> dict | None:
    """Compare actual peaks on this event's postmeal window."""
    active = np.flatnonzero(np.asarray(row["inputs"][shape.ode.MEAL]) > 0)
    if not len(active):
        return None
    return _witness(
        np.asarray(row["time"]),
        np.asarray(row["targets"]["I"]),
        np.asarray(predicted_I),
        max(0, int(active[0]) - 1),
    )


def _valid_parent(ep, rows):
    base._validate(ep, "simulated")
    ids = [r["trajectory_id"] for r in rows]
    if (
        ep.get("fit_source") != "simulated"
        or "revision" in ep
        or len(ids) != len(set(ids))
        or not ids
        or not all(i.startswith("train_") for i in ids)
        or set(ids) != set(ep["reference"]["fit_ids"])
        or set(ids) != set(ep["fit_ids"])
    ):
        raise ValueError("Require the original parent and its public fitting events")


class Panel:
    """Reuse frozen forcing, parent peak witnesses and original feature tolerances."""

    def __init__(self, ep: dict, rows: list[dict]):
        _valid_parent(ep, rows)
        self.ep = ep
        self.rows = rows
        self.ids = [r["trajectory_id"] for r in rows]
        self.f, gp = base._glucose(ep, rows, "simulated", ep["reference"]["substeps"])
        self.drives = shape.Drives.prepare(ep, self.f, gp)
        self.gp = gp[:, :: self.f.substeps]
        self.truth = np.array([r["targets"]["I"] for r in rows])
        self.legacy = base.InsulinEvidence.from_fit(rows, ep["reference"])
        self.meals = recovery._meals(rows, self.truth)
        self.meal_ix = np.array([m.row for m in self.meals], dtype=int)
        self.obs_pairs = {
            m.row: peak_pair(m.time, rows[m.row]["targets"], m.start)
            for m in self.meals
        }
        # The last columns guard the timing and height of each observed peak
        # separately, including when another peak in that same meal still fails.
        peaks = max((len(m.peak_times) for m in self.meals), default=0)
        self.applicable = np.zeros((len(rows), 5 + 2 * peaks), dtype=bool)
        for m in self.meals:
            i = m.row
            self.applicable[i, : 5 + 2 * len(m.peak_times)] = True
            self.applicable[i, 2] = m.late_change is not None
            self.applicable[i, 3] = self.obs_pairs[i]["lag_min"] is not None
        for i, row in enumerate(rows):
            if not any(row["inputs"][shape.ode.MEAL]) and not any(
                row["inputs"][shape.ode.INFUSION]
            ):
                self.applicable[i, 0] = True
        self.original = self.curves(ep["parameters"], None, 0)
        self.original_witness, self.guard = self.checks(self.original)
        self.extra = []
        for m in self.meals:
            j, y = m.row, self.original[m.row]
            peaks, props = find_peaks(y[m.start :], prominence=PROMINENCE)
            bad = {
                r["index"] for r in self.original_witness[self.ids[j]]["extra_peaks"]
            }
            for k, left, right in zip(
                peaks + m.start,
                props["left_bases"] + m.start,
                props["right_bases"] + m.start,
                strict=True,
            ):
                if k in bad:
                    # The higher base determines this peak's prominence.
                    other = left if y[left] > y[right] else right
                    self.extra.append(
                        (j, k, other, self.truth[j, k] - self.truth[j, other])
                    )

    def curves(self, p, edit, strength):
        return _insulin(
            self.drives, self.f, self.ep | {"parameters": p}, edit, strength
        )[:, :: self.f.substeps]

    def checks(self, curves):
        guards = np.zeros_like(self.applicable)
        w = {}
        for m in self.meals:
            i, y = m.row, curves[m.row]
            event = _witness(m.time, self.truth[i], y, m.start)
            w[self.ids[i]] = event
            levels = m.level_errors(y)
            guards[i, 0] = abs(levels[0]) <= 1
            guards[i, 1] = abs(levels[1]) <= 1
            if len(levels) == 3:
                guards[i, 2] = abs(levels[2]) <= 1
            pair = peak_pair(m.time, {"Gp": self.gp[i], "I": y}, m.start)
            obs = self.obs_pairs[i]["lag_min"]
            guards[i, 3] = (
                obs is not None
                and pair["lag_min"] is not None
                and abs(obs - pair["lag_min"]) <= TIMING_MIN
            )
            guards[i, 4] = event["passed"]
            for k, match in enumerate(event["matches"]):
                if match["predicted"] is not None:
                    guards[i, 5 + 2 * k] = "mistimed" not in match["issues"]
                    guards[i, 6 + 2 * k] = "height" not in match["issues"]
        # On fasting events retain any previously accurate final-hour response.
        for i, row in enumerate(self.rows):
            if self.ids[i] not in w and not any(row["inputs"][shape.ode.INFUSION]):
                t = np.asarray(row["time"])
                guards[i, 0] = (
                    np.mean((curves[i] - self.truth[i])[t >= t[-1] - 60] ** 2)
                    <= ABSOLUTE_INSULIN**2
                )
        return w, guards

    def metrics(self, y):
        w, guards = self.checks(y)
        return (
            np.array([w[k]["loss"] if k in w else 0 for k in self.ids]),
            (self.guard & ~guards).sum(axis=1),
            np.mean((y[:, 1:] - self.truth[:, 1:]) ** 2, axis=1),
        )

    def residual(self, y):
        """Add observed peak/shoulder, tail and actual spurious peak contrasts."""
        original = self.legacy.residuals(y)
        targeted, _ = recovery._target(self.meals, y)
        extra = [
            max(0.0, y[i, p] - y[i, q] - dy - ABSOLUTE_INSULIN) / ABSOLUTE_INSULIN
            for i, p, q, dy in self.extra
        ]
        return np.concatenate(
            (original, targeted, np.asarray(extra) / np.sqrt(max(1, len(extra))))
        )


def _best(metrics, mask, indices=None):
    """Prefer protected features, then witnessed peak loss, then curve error."""
    if indices is None:
        indices = np.arange(len(metrics))
    guards = metrics[indices, 1][:, mask].sum(axis=1)
    peak = metrics[indices, 0][:, mask].mean(axis=1)
    mse = metrics[indices, 2][:, mask].mean(axis=1)
    return int(indices[np.lexsort((indices, mse, peak, guards))[0]])


def _profile(panel: Panel, edit):
    ep = panel.ep
    p = ep["parameters"]
    parameter = GAINS[edit.source]
    original_gain = p[parameter]
    lo, hi = base.model.base.parameter_spec("secretion")[parameter][1:]
    gains = sorted(
        {
            original_gain,
            *np.clip(original_gain * np.array(GAIN_FACTORS), lo, hi),
            float(np.clip(1.0, lo, hi)),
        }
    )
    # Place the parent first for ties in all scores. All edits include its exact curve.
    coords = [(0.0, original_gain)]
    coords += [
        (float(x), float(a))
        for x in GRID[edit.kind]
        for a in gains
        if (x, a) != coords[0]
    ]
    metrics = np.array(
        [panel.metrics(panel.curves(p | {parameter: a}, edit, x)) for x, a in coords]
    )
    n = len(panel.ids)
    plain = np.flatnonzero(np.array([x == 0 for x, _ in coords]))
    comparisons = {}
    for i in range(n):
        other = np.arange(n) != i
        a, b = _best(metrics, other, plain), _best(metrics, other)
        comparisons[panel.ids[i]] = {
            "reference_loss": float(metrics[a, 0, i]),
            "edit_loss": float(metrics[b, 0, i]),
            "lost_guards_reference": int(metrics[a, 1, i]),
            "lost_guards_edit": int(metrics[b, 1, i]),
        }
    # An otherwise correct curve can acquire spurious peaks, so include all meal events.
    ref = [comparisons[k]["reference_loss"] for k in panel.original_witness]
    edited = [comparisons[k]["edit_loss"] for k in panel.original_witness]
    support = rules.support(ref, edited)
    best = _best(metrics, np.ones(n, dtype=bool))
    x, a = coords[best]
    lost_edit = sum(v["lost_guards_edit"] for v in comparisons.values())
    lost_ref = sum(v["lost_guards_reference"] for v in comparisons.values())
    candidate = {
        "id": edit.key,
        "kind": edit.kind,
        "source": edit.source,
        "modifier": edit.modifier,
        "start_strength": x,
        "start_gain": a,
        "support": support,
        "event_comparisons": comparisons,
        "all_fit_mean_loss": float(metrics[best, 0, panel.meal_ix].mean()),
        "all_fit_pass": bool(
            np.all(metrics[best, 0, panel.meal_ix] == 0)
            and np.all(metrics[best, 1] == 0)
        ),
        "guard_losses": [lost_ref, lost_edit],
        "screen_evaluations": len(coords),
    }
    candidate["supported"] = bool(
        support["supported"] and lost_edit <= lost_ref and x != 0
    )
    candidate["support"] = support | {"supported": candidate["supported"]}
    candidate["rank"] = [-support["mean_reduction"], candidate["all_fit_mean_loss"]]
    witnesses, guards = panel.checks(panel.curves(p | {parameter: a}, edit, x))
    candidate["resolved"] = bool(guards[panel.applicable].all())
    candidate["profile_witness"] = witnesses
    return candidate


def propose(ep: dict, fit_rows: list[dict], max_branches: int = 2) -> dict:
    """Run the shared expansion controller on out-of-event T2 fitting profiles."""
    if len(fit_rows) < 2:
        raise ValueError("Require at least two fitting events for cross-event profiles")
    panel = Panel(ep, sorted(fit_rows, key=lambda r: r["trajectory_id"]))
    result = rules.expand_and_rank(
        tuple(GAINS),
        panel.original_witness.values(),
        lambda e: _profile(panel, e),
        width=max_branches,
    )
    levels = result["stages"]
    candidates = {"linear": dict(LINEAR)} | result["profiles"]
    return {
        "protocol": result["protocol"],
        "fit_ids": panel.ids,
        "triggers": panel.original_witness,
        "levels": levels,
        "generated": result["initial"] + result["expanded"],
        "supported": levels[-1]["supported"] if levels else [],
        "initial_selected": levels[0]["shortlist"] if levels else [],
        "selected": result["shortlist"],
        "candidates": candidates,
        "reason": result["reason"],
        "expanded_family": result["expanded_family"],
        "screen_evaluations": sum(
            v.get("screen_evaluations", 0) for v in candidates.values()
        ),
    }


def fit(ep: dict, fit_rows: list[dict], candidate: dict, *, budget: int = 1200) -> dict:
    """Fit the control or nominated edit with equal charged simulator-call ceilings."""
    if type(budget) is not int or budget < 2:
        raise ValueError("Require at least two evaluations")
    panel = Panel(ep, sorted(fit_rows, key=lambda r: r["trajectory_id"]))
    p = ep["parameters"]
    edit = _edit(candidate)
    free = [
        k
        for k in base.INSULIN_PARAMETERS
        if k != "i_infusion" or np.any(panel.f.infusion)
    ]
    spec = base.model.base.parameter_spec("secretion")
    lower, upper = np.array([spec[k][1:] for k in free]).T
    orig = np.array([p[k] for k in free])
    start = orig.copy()
    if edit:
        start[free.index(GAINS[edit.source])] = candidate["start_gain"]
        orig = np.r_[orig, 0.0]
        start = np.r_[start, candidate["start_strength"]]
        lower = np.r_[lower, min(GRID[edit.kind])]
        upper = np.r_[upper, max(GRID[edit.kind])]
    if not np.isfinite(start).all() or np.any(start < lower) or np.any(start > upper):
        raise ValueError("Invalid warm start")
    calls = 0
    best_rank = None
    best = orig.copy()

    def residual(v):
        nonlocal calls, best_rank, best
        if calls >= budget:
            raise shape.ode._Ceiling
        calls += 1
        params = p | dict(zip(free, v[: len(free)], strict=True))
        y = panel.curves(params, edit, v[-1] if edit else 0.0)
        r = panel.residual(y)
        loss, guards, _ = panel.metrics(y)
        rank = (int(sum(guards)), float(np.mean(loss)), float(r @ r))
        if not np.isfinite(rank).all():
            raise ValueError("Nonfinite objective")
        if best_rank is None or rank < best_rank:
            best_rank, best = rank, v.copy()
        return r

    residual(orig)
    original_rank = best_rank
    if not np.array_equal(start, orig):
        residual(start)
    try:
        sol = least_squares(
            residual, start, bounds=(lower, upper), method="trf", max_nfev=budget
        )
        status = "converged" if sol.success else "evaluation_limit"
    except shape.ode._Ceiling:
        status = "evaluation_limit"
    return ep | {
        "revision_id": candidate["id"],
        "revision": {k: candidate[k] for k in ("id", "kind", "source", "modifier")},
        "strength": float(best[-1]) if edit else 0.0,
        "parameters": p | dict(zip(free, best[: len(free)].tolist(), strict=True)),
        "fit_ids": panel.ids,
        "rank": list(best_rank),
        "archived_rank": list(original_rank),
        "objective": best_rank[-1],
        "nfev": calls,
        "budget": budget,
        "status": status,
        "start_strength": candidate["start_strength"],
        "start_gain": candidate["start_gain"],
    }
