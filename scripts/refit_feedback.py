"""Probe one frozen secondary mismatch without replacing the locked model."""

from __future__ import annotations

from autoformalism.research.feedback_limits import Limits
from scripts import continue_guarded_response as release
from scripts import protected_response as recovery

ARMS = ("prior", "strict")
STARTS = ("locked", "restricted")


class WindowSearch(release._Preserve):
    """Use the prior solver and all its original protections in both arms."""

    def __init__(self, engine, packet, evidence, budget, arm):
        if arm not in ARMS:
            raise ValueError("Invalid protection arm")
        super().__init__(
            engine, packet["restricted"], [], budget, "effects", packet["original"]
        )
        self.limits = Limits(engine, evidence, packet["curves"])
        self.strict = arm == "strict"
        self.fn = self.limits.objective
        locked = engine.vector(packet["fit"]["parameters"])
        shift = self.encode(locked)
        self.lo -= shift
        self.hi -= shift
        self.origin = locked

    def additional_guards(self, errors):
        prior = super().additional_guards(errors)
        return prior + (self.limits.guards(errors) if self.strict else ())


def engine_for(packet):
    return recovery._engine(
        packet["contract"],
        packet["spec"],
        packet["train"],
        packet["seed"],
        packet["fit"]["rk4_substeps"],
    )


def start_for(packet, start):
    if start not in STARTS:
        raise ValueError("Unknown window start")
    return (packet["fit"] if start == "locked" else packet["restricted"]["fit"])[
        "parameters"
    ]


def solve(packet, evidence, arm, start, budget):
    """Run one start. Return a checkpoint even when the terminal was infeasible."""
    e = engine_for(packet)
    search = WindowSearch(e, packet, evidence, budget, arm)
    initial = start_for(packet, start)
    shot = search.run(initial)
    return {
        "arm": arm,
        "start": start,
        "initial": initial,
        "budget": budget,
        "free": len(search.names),
        "steps": e.substeps,
        "shot": shot,
    }
