"""Carry every formal scientific obligation through a joint assessment.

The conditioning protocol (access, initialization, noise, units and solver
semantics) is distinct from the mechanism and input-use hypotheses here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from autoformalism.research import formal_contract, formal_task
from scripts.graph_release import contrasts
from scripts.graph_release.causal_assess import closed
from scripts.graph_release.topology import Clause, Fact

from . import crossing, questions
from .inference import Bank


@dataclass(frozen=True)
class Obligation:
    """One positive disjunction or a prohibition on all its members."""

    key: str
    facts: Clause
    forbid: bool = False
    extra_semantics: bool = False

    def __post_init__(self):
        if not self.key or (
            not self.facts and (self.forbid or not self.extra_semantics)
        ):
            raise ValueError("An empty graph condition needs a semantic predicate")


def compile_task(task: formal_task.Task) -> tuple[Obligation, ...]:
    """Use only necessary graph implications, never stronger solver assumptions."""
    rules = formal_contract.obligations(task)
    items = []
    for name, keys, forbid in (
        ("use", rules["required_inputs"], False),
        ("exclude", rules["excluded_sources"], True),
    ):
        for source in keys:
            kinds = ("path", "initial") if forbid else ("path",)
            facts = frozenset(
                Fact(source, target, kind)
                for target in rules["targets"]
                for kind in kinds
            )
            items.append(Obligation(f"{name}/{source}", facts, forbid))
    lookup = {p["requirement_id"]: p for p in rules["required_paths"]}
    for i, m in enumerate(task.mechanisms, 1):
        p = lookup.get(f"path_{i}")
        facts = (
            frozenset({Fact(p["source"], p["target"], p["kind"])}) if p else frozenset()
        )
        items.append(
            Obligation(
                f"mechanism/{i}/{m.kind}",
                facts,
                extra_semantics=not isinstance(m, formal_task.Path),
            )
        )
    return tuple(items)


def labels(
    bank: Bank,
    obligations: Sequence[Obligation],
    *,
    verified: Mapping[str, questions.Labels] | None = None,
) -> dict[str, questions.Labels]:
    """Label predeclared graph alternatives whose facts are treated as active.

    A loss/balance/feedback/storage predicate needs separate mechanistic
    verification. A necessary path cannot silently certify the full predicate.
    """
    answers = {}
    verified = verified or {}
    if set(verified) - {x.key for x in obligations}:
        raise ValueError("Unrecognized verified statement")
    for rule in obligations:
        if rule.key in answers:
            raise ValueError("Duplicate statement")
        supplied = verified.get(rule.key, (None,) * len(bank))
        values = []
        for model, label in zip(bank, supplied, strict=True):
            if label is not None and type(label) is not bool:
                raise ValueError("Expected Boolean or unknown")
            reaches = bool(rule.facts & model.support)
            necessary = not reaches if rule.forbid else reaches or not rule.facts
            if label is True and not necessary:
                raise ValueError("Verified mechanism lacks its necessary graph facts")
            if not necessary:
                values.append(False)
            elif rule.extra_semantics or label is not None:
                values.append(label)
            else:
                values.append(True)
        answers[rule.key] = tuple(values)
    return answers


def implications(
    obligations: Sequence[Obligation],
    evidence: Sequence[contrasts.Witness | crossing.Crossing],
) -> dict:
    """Reason from data-forced positive disjunctions, without trusting other clauses.

    A single disjunction can conflict with the union of prohibitions even when
    neither prohibition alone can be challenged. No evidence of exclusion is
    inferred merely because two observed responses agree.
    """
    if not obligations or len({r.key for r in obligations}) != len(obligations):
        raise ValueError("Need distinct obligations")
    if any(not w.clause for w in evidence):
        return {
            "whole": "incompatible_preparation_or_error_assumptions",
            "components": {},
            "conflicts": [],
        }

    def matching(facts):
        bans = closed(facts)
        return [i for i, w in enumerate(evidence) if w.clause <= bans]

    components = {}
    union = set()
    for r in obligations:
        ids = matching(r.facts)
        status = "unresolved"
        if r.forbid:
            union.update(r.facts)
            if ids:
                status = "challenge"
        elif ids and not r.extra_semantics:
            status = "support"
        components[r.key] = {"decision": status, "graph_witnesses": ids}
    conflicts = matching(union)
    decision = "unresolved"
    if conflicts:
        decision = "challenge"
    elif all(x["decision"] == "support" for x in components.values()):
        decision = "support"
    return {"whole": decision, "components": components, "conflicts": conflicts}


def calibrated(
    task: formal_task.Task, rows: list[dict], *, sigma: dict[str, float], alpha: float
) -> dict:
    """One simultaneous evidence band, under explicit external noise assumptions.

    Only use independently justified scales, exact starts, common deterministic
    evolution and known supplied signals. This does not consult fitted models.
    """
    if not rows or set(task.names("targets")) != set(sigma):
        raise ValueError("Need scales for the targets of this task")
    for role, key in (
        ("external_inputs", "inputs"),
        ("auxiliaries", "auxiliaries"),
        ("fixed_covariates", "covariates"),
        ("targets", "targets"),
    ):
        if any(set(row[key]) != set(task.names(role)) for row in rows):
            raise ValueError("Observed roles differ from the declared task")
    radii = crossing.simultaneous_errors(rows, sigma, alpha)
    evidence = (*contrasts.bounded(rows, radii), *crossing.bounded(rows, radii))
    return {
        "alpha": alpha,
        "radii": radii,
        "witnesses": [w.report() for w in evidence],
        **implications(compile_task(task), evidence),
    }
