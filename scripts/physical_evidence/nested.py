"""Which of several prespecified nested measurement claims is supported?

A single fixed experiment, coordinate, prior family and likelihood are shared.
Later claims add exclusions. The first failed gate ends endorsement. Never
interpret a derived feature as a second independent measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import bayes, decision, geometry
from .geometry import Panel, Policy, Space


@dataclass(frozen=True)
class Claims:
    """A common measurement target and an ordered sequence of rival groups."""

    proposed: Space
    groups: tuple[tuple[Space, ...], ...]

    def __post_init__(self):
        if not self.groups or any(not g for g in self.groups):
            raise ValueError("Give one or more nonempty groups")
        # Validate dimensions and labels without suppressing earlier levels
        # when a later rival reproduces the target.
        Panel((self.proposed, *(s for group in self.groups for s in group)))

    @property
    def panels(self) -> tuple[Panel, ...]:
        spaces = (self.proposed,)
        out = []
        for group in self.groups:
            spaces = (*spaces, *group)
            out.append(Panel(spaces))
        return tuple(out)

    def evaluate(
        self,
        prior: bayes.Mixture,
        averages: np.ndarray,
        sd: float,
        policy: Policy,
    ) -> tuple[np.ndarray, list[dict]]:
        """Highest consecutive passing level (one-based) for each experiment.

        Zero means no claim. The first draw has a receipt at every reached
        level. Unsupported numerical equivalence blocks that and later levels.
        """
        y = geometry.rows(averages, self.proposed.n)
        depth = np.zeros(len(y), dtype=int)
        receipts = []
        for j, p in enumerate(self.panels):
            active = np.flatnonzero(depth == j)
            if not len(active):
                break
            if p.blockage:
                if active[0] == 0:
                    receipts.append({"status": "withheld", "reason": p.blockage})
                break
            result = decision.evaluate(p, prior, y[active], sd, policy)
            if active[0] == 0:
                post = result.posterior
                ok = bool(result.robust_endorse[0])
                receipts.append(
                    {
                        "status": "endorsed" if ok else "unresolved",
                        "labels": p.labels,
                        "joint_p": float(result.p_values[0].max()),
                        "posterior_lower": float(post.robust[0].min()),
                        "nominal_upper": float(post.probability.upper[0].max()),
                    }
                )
            depth[active[result.robust_endorse]] += 1
        return depth, receipts

    def assess(
        self, prior: bayes.Mixture, mean_reading: np.ndarray, sd: float, policy: Policy
    ) -> dict:
        """One receipt for fixed data. SD refers to each coordinate of the average."""
        y = geometry.rows(mean_reading, self.proposed.n)
        if len(y) != 1:
            raise ValueError("A single averaged measurement vector is required")
        depth, receipts = self.evaluate(prior, y, sd, policy)
        count = int(depth[0])
        return {
            "endorsed_levels": count,
            "endorsed_exclusions": [
                t.label for group in self.groups[:count] for t in group
            ],
            "levels": receipts,
            "causal_role": "not_assessed",
        }


def tracking(coordinate: Space, additions: tuple[tuple[Space, ...], ...]) -> Claims:
    """Begin with a single constant rival and then exclude any supplied groups."""
    constant = Space.affine("constant", np.ones(coordinate.n))
    return Claims(coordinate, ((constant,), *additions))
