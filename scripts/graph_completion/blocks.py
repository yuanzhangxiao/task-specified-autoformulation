"""Complementary groups for a conditional, whole-event stability check."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from scripts.feedback_paths.integrate import inputs
from scripts.flow_verifier.verify import Context
from scripts.independent_verifier.training import Training
from scripts.model_discovery.inputs import Problem


@dataclass(frozen=True)
class Split:
    train: tuple[int, ...]
    omit: tuple[int, ...]


def _key(q):
    """Comparable values in role order, without identifiers or channel names."""
    return (
        tuple(q["initial"].values()),
        tuple(q["covariates"].values()),
        tuple(q["time"]),
        tuple(tuple(v) for v in (q["inputs"] | q["auxiliaries"]).values()),
    )


def assignment(t: Training) -> list[Split]:
    """Keep both matched starts and repeats of the same whole command together.

    A single shared preparation can leave no viable independent groups.
    Returning no split then prevents an unsupported cross-fit promotion.
    """
    roles = t.brief.task
    questions = [inputs(r) for r in t.rows]
    for q in questions:
        for field, role in (
            ("initial", "targets"),
            ("inputs", "external_inputs"),
            ("auxiliaries", "auxiliaries"),
            ("covariates", "fixed_covariates"),
        ):
            q[field] = {k: q[field][k] for k in roles.names(role)}
    keys = [_key(q) for q in questions]
    groups = [{i} for i in range(len(keys))]
    for i, j in combinations(range(len(keys)), 2):
        if keys[i][:2] == keys[j][:2] or keys[i][1:] == keys[j][1:]:
            group = groups[i] | groups[j]
            for index in group:
                groups[index] = group
    components = {tuple(sorted(g)) for g in groups}
    if len(components) < 3:
        return []
    bins = [[], [], []]
    for block in sorted(
        components, key=lambda g: (-len(g), sorted(keys[i] for i in g))
    ):
        min(bins, key=len).extend(block)
    order = sorted(range(len(keys)), key=keys.__getitem__)
    return [
        Split(
            tuple(i for i in order if i not in hold),
            tuple(i for i in order if i in hold),
        )
        for hold in bins
    ]


def complement(p: Problem, split: Split) -> Problem:
    """Drop every fitted quantity, full-sample scale, answer and post-start trace."""
    all_indices = (*split.train, *split.omit)
    if (
        not split.train
        or not split.omit
        or sorted(all_indices) != list(range(len(p.data.rows)))
        or p.data.noisy
        or any(p.context.observations.sd.values())
        or not p.data.measured.all()
    ):
        raise ValueError("Need disjoint complete clean groups")
    rows = [p.data.rows[i] for i in split.train]
    t = Training.prepare(p.data.brief, rows)
    law = {
        "exact": [
            "starts",
            "time",
            "external_inputs",
            "auxiliaries",
            "fixed_covariates",
        ],
        "clipping": False,
        "protocol": "measured-targets-v1",
        "post_start_errors": "none",
        "target_sd": dict.fromkeys(t.brief.task.names("targets"), 0.0),
    }
    ctx = Context.build(t, p.context.program, law, 0.0, 0.0, p.context.limits)
    return Problem(t, ctx, (), {})
