"""Shortlist fixed-rate endpoints within one memory family using fitting events."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isclose, isfinite
from numbers import Real

from autoformalism.research.memory_forecast_selection import _panel

PROTOCOL = "fitting-shape-shortlist-1"
MAX_PROFILES = 3


def _finite(value: Real, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Expected finite {label}")
    return float(value)


def shortlist_profiles(
    cells: Sequence[Mapping], parent_fitting: Mapping, *, limit: int = MAX_PROFILES
) -> dict:
    """Select matched fitting-only portfolios from one parent/driver/solver arm.

    Pass verified finite profile endpoints only. Their fitting-event measurements
    must match the parent's event inventory and observation-dependent masks.
    A model hash covers all forecast-affecting parameters, including hidden
    initialization. Deduplication is local to this one family. Two parameter
    vectors with identical metrics can forecast differently on another event.

    A strict Pareto improvement weakly reduces all of the failed turn verdict,
    failed shape count, lost parent-pass count and fitting loss, with at least
    one strict reduction. Extra shape slots use this frontier. The original
    minimum-loss representative always keeps a slot, including rate-grid ties.
    The loss-only control gets exactly as many selection evaluations. No score
    on another panel enters this function.
    """
    if type(limit) is not int or not 1 <= limit <= MAX_PROFILES:
        raise ValueError(f"Expected a shortlist limit between 1 and {MAX_PROFILES}")
    parent_events = parent_fitting["events"]
    if not parent_events or any(
        not isinstance(e, str) or not e.startswith("train_") or len(e) <= 6
        for e in parent_events
    ):
        raise ValueError("Expected named fitting events for the parent")
    expected = set(parent_events)
    masks = {}
    parent_passed, _, _, errors = _panel(parent_fitting, expected, masks)
    if errors:
        raise ValueError("The parent needs complete fitting forecasts")

    metrics, quality, loss_order = {}, {}, {}
    for cell in cells:
        key, model = cell["id"], cell["model_sha256"]
        if not isinstance(key, str) or not key or key in metrics:
            raise ValueError("Expected distinct, nonempty profile IDs")
        if (
            not isinstance(model, str)
            or len(model) != 64
            or any(c not in "0123456789abcdef" for c in model)
        ):
            raise ValueError("Expected a canonical model SHA-256")
        a = _finite(cell["feedback"], "target feedback")
        decay = _finite(cell["decay"], "lag decay")
        loss = _finite(cell["train_nmse"], "fitting loss")
        signed = cell["turns_reproduced"]
        if decay <= 0 or loss < 0 or type(signed) is not bool:
            raise ValueError("Invalid fitted rate, loss or turn verdict")
        _, failed, measured, errors = _panel(cell["fitting"], expected, masks)
        if errors or measured is None:
            raise ValueError(
                "Each shortlisted profile needs complete fitting forecasts"
            )
        if not isclose(loss, float(measured), rel_tol=1e-13, abs_tol=0.0):
            raise ValueError("Profile loss differs from fitting-event measurements")
        lost = parent_passed & failed
        metrics[key] = {
            "model_sha256": model,
            "feedback": a,
            "decay": decay,
            "train_nmse": loss,
            "turns_reproduced": signed,
            "failed_shape_checks": len(failed),
            "lost_parent_checks": len(lost),
        }
        quality[key] = (not signed, len(failed), len(lost), loss)
        # profile_memory traverses the numerical (feedback, decay) grid in
        # increasing order and keeps the first exact minimum.
        loss_order[key] = (loss, a, decay, key)

    aliases, representatives = {}, {}
    for key in sorted(metrics, key=loss_order.__getitem__):
        model = metrics[key]["model_sha256"]
        representative = representatives.setdefault(model, key)
        if quality[key] != quality[representative]:
            raise ValueError("Identical model hashes yielded different fitting scores")
        aliases.setdefault(representative, []).append(key)

    def dominates(left, right):
        return quality[left] != quality[right] and all(
            a <= b for a, b in zip(quality[left], quality[right], strict=True)
        )

    # Representatives remain in the archived minimum-loss order.
    ranked = list(aliases)
    frontier = [k for k in ranked if not any(dominates(j, k) for j in ranked)]
    selected = ranked[:1]
    priorities = (
        lambda k: (quality[k][0], quality[k][1], loss_order[k]),
        lambda k: (quality[k][0], quality[k][2], quality[k][1], loss_order[k]),
    )
    for priority in priorities:
        available = [k for k in frontier if k not in selected]
        if len(selected) == limit or not available:
            break
        selected.append(min(available, key=priority))
    return {
        "policy": PROTOCOL,
        "limit": limit,
        "fitting_events": sorted(expected),
        "single": ranked[:1],
        "loss_only": ranked[: len(selected)],
        "shape": selected,
        "frontier": frontier,
        "aliases": aliases,
        "metrics": metrics,
        "counts": {
            "cells": len(cells),
            "distinct_models": len(ranked),
            "frontier": len(frontier),
            "nominated_per_policy": len(selected),
        },
    }
