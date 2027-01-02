"""One common replay and a nested separate screen on exactly the same points."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.boundary_portfolio import continuation as old
from scripts.function_revision import optimize, screen
from scripts.graph_completion import review, trace
from scripts.graph_release import locks
from scripts.guarded_completion import diagnostic
from scripts.information_revision import admission as inherited
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import admit, fit, proof
from scripts.model_discovery.inputs import Problem
from scripts.robust_transfer import backup, menu, models
from scripts.robust_transfer.surgery import Seed

from . import safety
from .metrics import Anchor


def scope(problem: Problem, route: dict):
    """Apply one clean-data gate. No threshold on a structural lower bound."""
    backup.verify(route)
    q = route["selected"]
    t = problem.data
    if route["supported"] != menu.supported(problem, q):
        raise ValueError("Different support")
    if not q or "readout" in q or "model" not in q:
        return None, "outside_ode_scope"
    if q.get("source") == "terminal":
        return None, "tied_offset"
    if q.get("held") or q["result"].get("factor", 1) != 1:
        return None, "held_output_or_nonstandard_mesh"
    if t.noisy or not t.measured.all():
        return None, "uncertain_observations"
    ev = Intervals(t)
    action, _ = trace.eligibility(ev, q)
    if action != "no_obstruction":
        return None, "needs_graph_completion" if action == "complete" else action
    if not ev.pairs:
        return None, "no_observed_contrast"
    backup.authenticate(problem, q)
    return ev, "complete"


def describe(anchor, x, q):
    """Measure the usual objective on the independent fine replay."""
    w = anchor.marks.w
    return q | {
        "shape": w.report(anchor.ev.t, x),
        "response": {"whole": w.responses.summary(x)},
    }


def adequate(mark, captures):
    return (
        max(mark[k] for k in ("nmse", "S", "D")) <= screen.ABS
        and captures["informative"] == captures["captured"]
    )


def protections(before, after):
    """Preserve earlier salient successes even on a partially matched response."""
    a, b = before["shape"], after["shape"]
    reasons = admit.shape_veto(a, b)
    for i, (p, q) in enumerate(zip(a["rows"], b["rows"], strict=True)):
        if p["captured"] and p["own_direction"] and not q["own_direction"]:
            reasons.append(f"winner_sign_{i}")
    left, right = [v["response"]["whole"]["pairs"] for v in (before, after)]
    for i, (p, q) in enumerate(zip(left, right, strict=True)):
        if (
            p["same_direction"]
            and p["energy_recovered"] > 0
            and not q["same_direction"]
        ):
            reasons.append(f"lost_direction_{i}")
    return reasons


def choose(endpoints, *, separate: bool):
    """Never trade an admission failure for lower error."""
    eligible = [
        e for e in endpoints if not e["common"] and (not separate or not e["separate"])
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda e: (e["scores"]["merit"], e["scores"]["nmse"], e["point"]["slot"]),
    )["point"]


@dataclass(frozen=True)
class Review:
    problem: Problem
    service: dict
    anchor: Anchor
    ref: fit.Reference
    before: dict
    metrics: dict
    boundary: dict
    designs: dict
    failed: dict
    history: tuple | None

    @classmethod
    def start(cls, problem, incumbent, ev, history=None):
        t = problem.data
        q = incumbent["selected"]
        if q.get("removal") and history is None:
            raise ValueError("Missing prior equation endorsement")
        x = fit.values(t, q)
        anchor = Anchor.build(ev, x)
        ref = fit.Reference.measure(t, anchor.marks.w, q)
        before = describe(anchor, x, q)
        stats = old.measures(before, ref)
        designs = {} if adequate(stats, anchor.captures) else safety.probes(t)
        return cls(
            problem,
            incumbent,
            anchor,
            ref,
            before,
            stats,
            proof.inspect(t, q),
            designs,
            safety.failures(t, q, designs),
            history,
        )

    def receipt(self):
        return {
            "metrics": self.metrics,
            "boundary": self.boundary,
            "probes": sorted(self.designs),
            "failed": self.failed,
            "split": self.anchor.describe(),
        }

    def qualify(self, raw: dict, slot: str) -> dict:
        """A failed fit is evidence of an attempt only."""
        q = self.service["selected"]
        point = {
            "model": q["model"],
            "addition": q["addition"],
            "result": raw,
            "source": "same_equation",
            "slot": slot,
            "rejected": raw["issues"],
        }
        report = {"point": point, "common": [], "separate": [], "probes": None}
        if raw["issues"]:
            report["common"].append("numerics")
        else:
            try:
                self._qualify(point, report)
            except optimize.FAILURES as exc:
                report["common"].append("unresolved_" + type(exc).__name__)
                report["detail"] = str(exc)[:200]
        report["common"] = sorted(set(report["common"]))
        point["admissible"] = not report["common"]
        return locks.plain(report)

    def _qualify(self, point, report):
        problem, t = self.problem, self.problem.data
        q = self.service["selected"]
        r = point["result"]
        why = report["common"]
        point["review"] = models.review(problem, point["model"], point["addition"], r)
        x = fit.values(t, point)
        measured = describe(self.anchor, x, point)
        marks = old.measures(measured, self.ref)
        report["scores"] = marks
        report["values"], report["separate"] = self.anchor.inspect(x, measured["shape"])
        point["shape"] = measured["shape"]
        why.extend(protections(self.before, measured))
        why.extend(
            inherited.external(
                problem, self.anchor.ev, Seed.parent(point), point, q, main=False
            )["lost"]
        )
        if not backup.protects(q, point):
            why.append("lost_support")
        point["boundary"] = proof.inspect(t, point)
        why.extend(safety.certificates(self.boundary, point["boundary"]))
        why.extend(
            k for k, v in diagnostic.losses(q["result"], r).items() if v["violation"]
        )
        if old.better(self.metrics["S"], marks["S"]):
            why.append("shape_increase")
        if not old.better(marks["merit"], self.metrics["merit"]):
            why.append("no_gain")
        point["ablation"] = safety.amendments(t, q, point)
        if any(not v["passed"] for v in point["ablation"]):
            why.append("lost_contribution")
        if self.history is not None:
            judge, offer, _ = self.history
            restored = point | {"source": offer.kind}
            judge.qualify(restored, offer)
            if not restored.get("admissible"):
                why.extend(restored.get("reasons") or ["previous_approval"])
            report["inherited"] = {
                k: restored[k]
                for k in ("admissible", "removal", "reasons")
                if k in restored
            }
        if not why:
            point["admissible"] = True
            proposed = review.package(problem, self.service, point)
            if proposed["alternatives"] != self.service["alternatives"]:
                why.append("reserve")
        if not why:
            failed = safety.failures(t, point, self.designs)
            report["probes"] = failed
            if failed.keys() - self.failed.keys():
                why.append("new_probe_failure")
