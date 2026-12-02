"""Nominate a bounded one-term edit using leave-one-fitting-event-out comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PROTOCOL = "conditional-whole-event-shape-nomination-1"


@dataclass(frozen=True)
class TermProfile:
    """Event losses for one candidate edit, including its nested linear model.

    losses[b, a, e] is mean squared prediction error on event e with shape
    parameter shapes[b] and gain gains[a]. Index zero of shapes is the original
    functional form. Every other coordinate of the parent is fixed.
    """

    shapes: np.ndarray
    gains: np.ndarray
    losses: np.ndarray
    parent_gain: float

    def validate(self, events: int) -> None:
        if (
            self.shapes.ndim != 1
            or self.gains.ndim != 1
            or len(self.shapes) < 2
            or not len(self.gains)
            or self.shapes[0] != 0
            or np.any(np.diff(self.shapes) <= 0)
            or np.any(np.diff(self.gains) <= 0)
            or not np.isfinite(self.shapes).all()
            or not np.isfinite(self.gains).all()
            or np.count_nonzero(self.gains == self.parent_gain) != 1
            or self.losses.shape != (len(self.shapes), len(self.gains), events)
            or not np.isfinite(self.losses).all()
            or np.any(self.losses < 0)
        ):
            raise ValueError("Invalid shape, gain, event losses or incumbent gain")


def _term(profile: TermProfile, names: list[str]) -> dict:
    """Profile the edit's gain and curvature without its scored event's losses."""
    losses = profile.losses
    archive_index = int(np.flatnonzero(profile.gains == profile.parent_gain)[0])
    parent = losses[0, archive_index]
    comparisons = {}
    relative_roundoff = 128 * np.finfo(float).eps
    for e, name in enumerate(names):
        keep = np.arange(len(names)) != e
        objective = losses[:, :, keep].mean(axis=-1)
        linear_gain = int(np.argmin(objective[0]))
        b, a = np.unravel_index(np.argmin(objective), objective.shape)
        # Exact or numerically indistinguishable inner losses favor the linear form.
        if objective[0, linear_gain] <= objective[b, a] * (1 + relative_roundoff):
            b, a = 0, linear_gain
        control, edited = float(losses[0, linear_gain, e]), float(losses[b, a, e])
        held = losses[:, :, e]
        # An event with a zero source gives identical curves at every curvature.
        # Compare each curvature to b=0 with the same gain.
        informative = np.max(np.abs(held - held[:1])) > relative_roundoff * held.max()
        comparisons[name] = {
            "linear_gain": float(profile.gains[linear_gain]),
            "candidate_gain": float(profile.gains[a]),
            "candidate_curvature": float(profile.shapes[b]),
            "linear_mse": control,
            "candidate_mse": edited,
            "parent_mse": float(parent[e]),
            "paired_mse_reduction": control - edited,
            "shape_changes_event_loss": bool(informative),
        }
    records = list(comparisons.values())
    informative = [r for r in records if r["shape_changes_event_loss"]]
    deltas = np.array([r["paired_mse_reduction"] for r in informative])
    mean = float(np.mean(deltas)) if len(deltas) else 0.0
    se = (
        float(np.std(deltas, ddof=1) / np.sqrt(len(deltas)))
        if len(deltas) > 1
        else None
    )
    wins = sum(
        r["paired_mse_reduction"]
        > relative_roundoff * max(r["linear_mse"], r["candidate_mse"])
        for r in informative
    )
    edited_loss = float(np.mean([r["candidate_mse"] for r in records]))
    parent_loss = float(np.mean(parent))
    supported = (
        wins >= 2
        and 2 * wins > len(informative)
        and se is not None
        and mean > se
        and edited_loss < parent_loss * (1 - relative_roundoff)
    )
    return {
        "supported": bool(supported),
        "events_with_lower_mse": int(wins),
        "informative_events": len(informative),
        "mean_paired_mse_reduction_informative": mean,
        "paired_standard_error_informative": se,
        "mean_linear_mse": float(np.mean([r["linear_mse"] for r in records])),
        "mean_candidate_mse": edited_loss,
        "mean_parent_mse": parent_loss,
        "events": comparisons,
        "curvature_grid": profile.shapes.tolist(),
        "gain_grid": profile.gains.tolist(),
    }


def nominate(event_ids: list[str], profiles: dict[str, TermProfile]) -> dict:
    """Return one eligible edit or retain the original equation under the rule.

    The parent parameters are conditional inputs. Only the edited gain and shape
    are reselected without the scored event. The standard error measures
    variation among these event contrasts; it is not a calibrated error rate.
    """
    if (
        len(event_ids) < 2
        or len(set(event_ids)) != len(event_ids)
        or not profiles
        or "retain_linear" in profiles
    ):
        raise ValueError("Expected distinct events and named alternative edits")
    terms = {}
    archived = None
    for name, profile in sorted(profiles.items()):
        profile.validate(len(event_ids))
        parent_loss = profile.losses[0, profile.gains == profile.parent_gain][0]
        if archived is not None and not np.allclose(
            archived, parent_loss, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Alternatives must share the same incumbent event losses")
        archived = parent_loss
        terms[name] = _term(profile, event_ids)
    survivors = [name for name, result in terms.items() if result["supported"]]
    # Compare alternatives on identical events and the same physical loss scale.
    decision = min(
        survivors,
        key=lambda name: terms[name]["mean_candidate_mse"],
        default="retain_linear",
    )
    tied = [
        name
        for name in survivors
        if np.isclose(
            terms[name]["mean_candidate_mse"],
            terms[decision]["mean_candidate_mse"],
            rtol=128 * np.finfo(float).eps,
            atol=0.0,
        )
    ]
    # Use the fixed ordering solely to spend one fit slot on a tied shortlist.
    if tied:
        decision = tied[0]
    return {
        "protocol": PROTOCOL,
        "decision": decision,
        "supported_edits": survivors,
        "tied_best_edits": tied,
        "fitting_ids": list(event_ids),
        "terms": terms,
        "rule": (
            "Profile one gain and a nested shape on all other fitting events. "
            "Require a majority of informative events improved (at least two), "
            "mean paired MSE reduction above one descriptive standard error, "
            "and lower overall MSE than the frozen parent. Rank supported edits "
            "by mean held-event MSE and break numerical ties by edit name."
        ),
    }
