"""Read complete local finalists. Never promote on the basis of a proxy loss."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.function_revision import optimize
from scripts.graph_completion import offers, review, trace
from scripts.guarded_completion import policy
from scripts.information_revision.intervals import Intervals
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import backup

from . import features, fit, proof


def read_starts(
    problem: Problem,
    folder: Path,
    pin: str,
    expected: str,
    structure: dict,
    full: dict | None,
):
    """Authenticate one scope and reopen qualified starts, including vetoed fits."""
    points, design = policy._finalists(problem, folder, pin, expected, structure, full)
    parent = p.load(folder / "results.json", pin)
    winners = []
    for kind in offers.REPLACE:
        options = []
        for slot, receipt in parent["slots"].items():
            if not slot.startswith(kind + "-"):
                continue
            if not slot[len(kind) + 1 :].isdigit():
                raise ValueError("Unknown local slot")
            data = p.load(folder / "slots" / (slot + ".json"), receipt)
            if (
                data["slot"] != slot
                or data["plan"] != parent["plan"]
                or data["offer"]["kind"] != kind
            ):
                raise ValueError("Unrelated previous opportunity")
            for j, point in enumerate(data["endpoints"]):
                if (
                    point["source"] != kind
                    or point["slot"] != f"{slot}.{j}"
                    or point["model"] != data["offer"]["seed"]["model"]
                    or point["addition"] is not None
                ):
                    raise ValueError("Wrong previous endpoint")
                if not point["rejected"]:
                    if point["result"]["issues"] or "review" not in point:
                        raise ValueError("Unqualified warm start")
                    options.append(point)
        if options:
            winners.append(min(options, key=_rank))
    return design, points[offers.CONTROL], winners


def _rank(point: dict):
    return point["result"]["loss"], point["slot"]


def reference(anchor: dict | None, starts: list[dict], comparison: dict | None):
    """Use the serving incumbent on full data, a purely local point otherwise."""
    if comparison is not None:
        return comparison
    return min(starts + ([anchor] if anchor else []), key=_rank, default=None)


def shape_veto(old: dict, new: dict) -> list[str]:
    """Protect capture and correct sign at the observed excursion if both held."""
    issues = features.lost(old, new)
    for i, (a, b) in enumerate(zip(old["rows"], new["rows"], strict=True)):
        if a["captured"] and a["signed_at_peak"] and not b["signed_at_peak"]:
            issues.append(f"direction_{i}")
    return issues


@dataclass(frozen=True)
class Judge:
    problem: Problem
    ev: Intervals
    diagnosis: trace.Diagnosis
    waves: features.Waves
    prior: dict | None
    baseline: dict | None
    incumbent: dict | None
    captures: dict

    @classmethod
    def build(cls, problem: Problem, structure: dict, ref: dict, old: dict | None):
        ev = Intervals(problem.data)
        if ev.impossible or ev.errors or ev.t.noisy:
            raise ValueError("Expected consistent clean data")
        d = trace.diagnose(ev, structure)
        if not d.gaps or not ev.pairs:
            raise ValueError("Unmatched or unobstructed graph")
        waves = features.Waves(ev)
        captures = waves.report(ev.t, fit.values(ev.t, ref))
        a = b = None
        if old is not None:
            a = review.signal(ev, d, old)
            b = ref | {"response": review.signal(ev, d, ref)}
        return cls(problem, ev, d, waves, old, a, b, captures)

    def qualify(self, q: dict, offer: offers.Offer):
        """A trial must earn all endorsements on the actual verified mesh."""
        if q["rejected"]:
            return
        try:
            t = self.ev.t
            q["boundary"] = proof.inspect(t, q)
            if not q["boundary"]["verified"]:
                q.update(reasons=["unverified_boundary"], admissible=False)
                return
            if self.prior is None:
                return
            q.update(
                review.audit(
                    self.problem,
                    self.ev,
                    self.diagnosis,
                    self.prior,
                    self.baseline,
                    q,
                    offer,
                )
            )
            if not q["admissible"]:
                return
            issues = policy.preserve(
                self.problem, self.ev, offer.seed, q, self.incumbent
            )
            if not backup.protects(self.incumbent, q):
                issues.append("lost_prior_commitment")
            report = self.waves.report(t, fit.values(t, q))
            q["shape"] = report
            issues.extend(shape_veto(self.captures, report))
            q.update(
                reasons=["prior_" + k for k in sorted(set(issues))],
                admissible=not issues,
            )
        except optimize.FAILURES as exc:
            q.update(reasons=["unresolved_" + type(exc).__name__], admissible=False)
