"""Common training-only prefixes, including branches with no function invitation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import runner, trials
from scripts.graph_release import locks
from scripts.model_discovery import forecast, inputs, pipeline
from scripts.verification_feedback import revise

from . import batch, diagnostic, plans


@dataclass(frozen=True)
class Ancestor:
    """A fixed graph before extension, including known-graph controls."""

    problem: inputs.Problem
    original: dict | None
    base: dict
    pin: str
    packet: str

    @classmethod
    def load(cls, packet: Path, request: Path, base_dir: Path, pin: str) -> Ancestor:
        problem = inputs.load(packet, request)
        _, base = forecast.model(packet, base_dir, pin)
        if (
            base["inputs"] != problem.identity
            or base["covered"] != problem.context.program.covered
            or base["primary"] not in {pipeline.MAIN, None}
        ):
            raise ValueError("Different training input, primary policy or annotations")
        fit = runner._ordinary(base)
        if fit is None or "readout" in fit["fit"]["option"]:
            row = runner._unsupported(fit, None)["selected"]
        else:
            row = trials.parent(problem, fit)
        return cls(problem, row, base, pin, packet.name)

    def profiles(self) -> dict:
        """In the whole-pipeline stratum keep the same proposer and repetition."""
        hosted = self.base.get("language", {}).get("profile")
        matched = {f"{m}.s{i}": p.profile(m, i) for m, i in plans.profiles()}
        roster = {k: v for k, v in matched.items() if not hosted or hosted == v}
        if not roster:
            raise ValueError("Unregistered parent profile")
        return roster


def version():
    """Bind training code and protocol, separately from any later scoring."""
    files = (
        Path(__file__),
        Path(diagnostic.__file__),
        Path(batch.__file__),
        Path(plans.__file__),
    )
    return {
        "comparison": {f.name: ids.sha(f) for f in files},
        "engine": runner.sources(),
        "protocol": ids.sha(plans.DOC),
        "settings": p.SETTINGS_SHA,
    }


def unaltered(winner):
    return {
        "selected": winner,
        "incumbent": "original" if winner else None,
        "language": None,
        "extra_directions": None,
        "slots": [],
        "work": {"starts": 0, "calls": 0, "audits": 0, "proposed_starts": 0},
    }


@dataclass(frozen=True)
class Screen:
    parent: Ancestor
    home: Path
    plan: str
    broaden: bool
    tier: str
    view: diagnostic.Prefix | None
    gate: dict
    verify: bool

    def save(self, stem: str, value: dict) -> str:
        return revise.record(self.home, stem, {"plan": self.plan, **value}, self.verify)

    def policy(self, arm: str, result: dict) -> str:
        w = result["selected"]
        return self.save(
            arm,
            {
                "parent": self.parent.pin,
                "packet": self.parent.packet,
                "arm": arm,
                "supported": bool(
                    w
                    and self.parent.base["covered"]
                    and w["review"]["grade"] == "supported"
                ),
                **result,
            },
        )

    def seal(self, transfer: Path) -> tuple[str, dict]:
        """Finish both matched deterministic controls before proposing functions."""
        original = unaltered(self.parent.original)
        policies = {"ancestor": self.policy("ancestor", original)}
        normal = self.view.library(standard=True) if self.view else original
        policies["library"] = self.policy("library", normal)
        if self.broaden:
            control = (
                self.view.library(standard=False)
                if self.view and self.tier != "standard"
                else normal
            )
            policies["broad_library"] = self.policy("broad_library", control)
        jobs = {}
        roster = self.parent.profiles()
        if self.view and self.view.site is not None:
            for label, profile in roster.items():
                invitation = self.view.invitation(profile)
                if self.verify:
                    tag = p.digest(invitation)
                    if p.load(transfer / "jobs" / (tag + ".json"), tag) != invitation:
                        raise ValueError("Altered invitation")
                else:
                    tag = batch.put(transfer, invitation)
                jobs[label] = tag
        doc = {
            "gate": self.gate,
            "tier": self.tier,
            "broaden": self.broaden,
            "previous": self.view.previous if self.view else None,
            "controls": policies,
            "profiles": roster,
            "jobs": jobs,
        }
        return self.save("prefix", doc), doc


def prepare(
    parent: Ancestor, home: Path, *, broaden: bool, verify: bool = False
) -> Screen:
    """One trigger decision tied to parent, observations, settings and code."""
    if broaden and parent.base.get("language"):
        raise ValueError("Whole discovery uses standard invitations only")
    binding = {
        "code": version(),
        "base": parent.pin,
        "original": ids.content_hash(locks.plain(parent.original)),
        "broaden": broaden,
        "identity": parent.problem.identity,
        "packet": parent.packet,
        "rows": ids.content_hash(locks.plain(parent.problem.data.rows)),
    }
    pin = revise.record(home, "binding", binding, verify)
    if not parent.original or "readout" in parent.original:
        why = "algebraic_readout" if parent.original else "no_primary_fit"
        return Screen(
            parent,
            home,
            pin,
            broaden,
            "closed",
            None,
            {"ask": False, "reason": why},
            verify,
        )
    ledger = trials.Ledger(parent.problem, home, pin, verify)
    view = diagnostic.prepare(ledger, parent.original, broader=broaden)
    return Screen(
        parent, home, pin, broaden, view.tier, view, view.primary["gate"], verify
    )


def bundle(root: Path, roster: dict[str, str], *, verify: bool = False) -> dict:
    """Expose only opaque job ids and model requests to the remote transfer worker."""
    if not roster:
        raise ValueError("Empty panel")
    jobs = {}
    for name, tag in sorted(roster.items()):
        obj = ids.read(root / "cases" / name / "prefix.json", tag)
        for label, value in obj["jobs"].items():
            key = ids.content_hash([name, label, tag])
            jobs[key] = value
    out = {"cases": roster, "jobs": jobs, "code": version()}
    pin = revise.record(root, "precommit", out, verify)
    dest = root / "transfer"
    transfer = batch.seal(dest, pin, jobs) if jobs else None
    if jobs:
        batch.jobs(dest, transfer)
    return {
        "panel": pin,
        "bundle": transfer,
        "invited": sum(
            bool(ids.read(root / "cases" / k / "prefix.json", v)["jobs"])
            for k, v in roster.items()
        ),
        "requests": len(jobs),
    }
