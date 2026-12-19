"""Separately budgeted conditional checks using actual nonlinear refits.

Both optimizations use the very same graph at zero gain. Removing the new
gain from the control's free coordinates preserves the parent exactly.
No change to any fit can be admitted by this research-only comparison.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts import matched_level_refit as ordinary
from scripts import matched_paired_refit as paired
from scripts import stability_probe as probe

CALLS = 160
POLICY = {
    "protocol": "conditional-stability-warm-1",
    "scope": "separate diagnostic, one nonlinear warm start per arm, fixed nomination",
    "budget_scope": "additional per label shared by both arms across both deletions",
    "calls_per_start": CALLS,
    "split": "two disjoint hash-ranked event pairs with retained schedule support",
}


def deletions(p: dict, mandatory: list[dict]) -> list[dict]:
    """Check only driver availability, never held losses, when defining groups."""
    base = probe.split(p["events"], mandatory)
    if not base:
        return []
    fixed = base[0]["fixed"]
    ids = set(p["events"])
    options = sorted(
        combinations(sorted(ids - set(fixed)), 2),
        key=lambda pair: content_hash(["warm-v1", *pair]),
    )
    chosen = []
    for pair in options:
        if any(set(pair) & set(g["held"]) for g in chosen):
            continue
        inner = [r for r in p["train"] if r["trajectory_id"] not in pair]
        if probe.fit_contrasts.opportunities(p["contract"], inner)["blockers"]:
            continue
        chosen.append(
            {"held": list(pair), "fit": sorted(ids - set(pair)), "fixed": fixed}
        )
        if len(chosen) == probe.GROUPS:
            return chosen
    return []


def _search(inner: dict, focus: str, control: list):
    if "restricted" in inner:
        data = paired.inputs(inner, CALLS)
        if data is None:
            raise ValueError("Missing paired evidence")
        search = paired.screen.extra.Protected(
            inner,
            inner,
            data["evidence"],
            data["choice"]["chosen"]["keys"],
            focus,
            CALLS,
        )
        for curves in control:
            paired.aligned.tighten(search, curves)
        return search
    return ordinary._Levels(
        inner,
        CALLS,
        [{"losses": ordinary._Levels(inner, CALLS).losses(c)} for c in control],
    )


def _warm(
    inner: dict, focus: str, gain: str, arm: str, control: list
) -> tuple[dict, list]:
    search = _search(inner, focus, control)
    if search.names[-1] != gain:
        raise ValueError("Expected trailing gain")
    if arm == "control":
        for name in ("active", "names", "units", "lo", "hi"):
            setattr(search, name, getattr(search, name)[:-1])
    shot = paired.solver.optimize(search, 0)
    params = shot["parameters"] or inner["fit"]["parameters"]
    replay = probe.refit_feedback.engine_for(inner).replay({"parameters": params})
    if not replay:
        raise ValueError("Nonlinear replay failed")
    curves = replay[1]["curves"]
    if "restricted" in inner:
        points = search.now.errors(curves)
        lost = search.now.compare(curves)["violations"]
        lost.extend(
            k
            for k, v in search.extra_losses(points).items()
            if v[0] > search.anchor[k] + paired.screen.extra.EXTRA_EPS
        )
    else:
        points = ordinary._errors(search.e, curves)
        actual = search.losses(curves)
        lost = [
            k
            for k, v in actual.items()
            if v > search.locked[k] + ordinary._allowance(k)
        ]
    if control and "restricted" not in inner:
        ref = search.losses(control[0])
        lost.extend(
            "control/" + k
            for k, v in actual.items()
            if v > ref[k] + ordinary._allowance(k)
        )
    if control and "restricted" in inner:
        ref = search.now.losses(search.now.errors(control[0]))
        lost.extend(
            "control/" + k
            for k, v in search.now.losses(points).items()
            if v[0] > ref[k][0] + paired.solver.EPS
        )
    loss = float(np.mean(search._objective(points) ** 2))
    if shot["objective"] is None or not np.isclose(
        loss, shot["objective"], rtol=1e-9, atol=1e-12
    ):
        lost.append("unconfirmed_replay")
    params = params.copy()
    if arm == "control" and params.pop(gain) != 0:
        raise ValueError("Changed control gain")
    result = {
        k: shot[k]
        for k in (
            "success",
            "terminal_matches",
            "calls",
            "stop",
            "before",
            "base_slack",
        )
    }
    result.update(
        parameters=params,
        objective=loss,
        violations=lost,
        violated_guards=len(lost),
        fallback=shot["parameters"] is None,
        per_target=replay[1]["per_target"],
    )
    return result, curves


def refit(p: dict, proposal: dict, fit_ids: list[str], focus: str) -> dict:
    rows = [r for r in p["train"] if r["trajectory_id"] in fit_ids]
    if sorted(r["trajectory_id"] for r in rows) != sorted(fit_ids) or set(
        fit_ids
    ) & set(p["omitted"]):
        raise ValueError("Wrong inner event set")
    inner, gain = probe._neutral(p, proposal, rows)
    control, curves = _warm(inner, focus, gain, "control", [])
    revision, _ = _warm(inner, focus, gain, "revision", [curves])
    return {
        "status": "nominated",
        "threshold": max(2e-8, 1e-4 * control["before"]),
        "control": control,
        "revision": revision,
        "gain": gain,
        "focus": focus,
        "fit": fit_ids,
        "scales": inner["fit"]["scales"],
    }
