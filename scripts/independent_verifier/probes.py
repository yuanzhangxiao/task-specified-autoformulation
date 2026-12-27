"""Ten generic graph motifs with two starts. Never read a scientific answer key."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from scripts.feedback_paths import fit, graph, nominate
from scripts.feedback_paths.public import Brief

from .training import Training, sparse_fit

MODES = nominate.FILTERS[:4] + nominate.COUPLED


@dataclass(frozen=True)
class Endpoints(Brief):
    """Defer measurements with no formal edges until after constructing the core."""

    @property
    def y(self) -> tuple[str, ...]:
        named = {n for s, t, _ in self.clauses() for n in (s, t)}
        return tuple(y for y in super().y if y in named) or super().y


def attach(core: graph.Model, b: Brief, extra: list[dict]) -> graph.Model:
    """Add first-order equations for all remaining measured targets.

    Give each its nominated input. Drop free intercepts before sharing a drive.
    A shared drive contributes to two derivatives with exactly the same gain.
    Absent capacity is recorded, never grounds for dropping an output.
    """
    flows = list(core.flows)
    for f in core.flows:
        if len(flows) + 2 * len(extra) > graph.MAX_FLOWS and not f.factors and f.free:
            flows.remove(f)
    for d in extra:
        flows.append(graph.Flow(("-" + d["y"],), "level", (d["y"],)))
    for d in extra:
        emit = "+" + d["y"]
        if len(flows) < graph.MAX_FLOWS:
            flows.append(graph.Flow((emit,), "level", (d["u"],), free=True))
            continue
        eligible = [
            i
            for i, f in enumerate(flows)
            if len(f.effects) == 1 and f.effects[0][0] == "+" and f.factors == (d["u"],)
        ]
        if not eligible:
            raise ValueError("insufficient process capacity for additional outputs")
        i = min(eligible, key=lambda j: (flows[j].free, j))
        flows[i] = replace(flows[i], effects=(*flows[i].effects, emit))
    m = replace(core, flows=tuple(flows))
    m.validate(b)
    return m


def roster(t: Training) -> dict:
    """Produce the entire roster before fitting any model."""
    b = t.brief
    focus = Endpoints(b.text, b.task)
    descriptors = nominate.preferences(b, t.data, None)
    selected = [r for r in descriptors if r["y"] in focus.y]
    extra = [r for r in descriptors if r["y"] not in focus.y]
    options = {}
    for i, label in enumerate(MODES):
        try:
            core = nominate.construct(focus, selected, label)
            model = attach(core, b, extra)
        except ValueError as exc:
            branch = {"unsupported": str(exc)}
        else:
            branch = {"model": asdict(model), "structure": model.key}
        for start in (0, 1):
            options[f"r{2 * i + start:02}"] = {"label": label, "start": start, **branch}
    return options


def trial(t: Training, option: dict) -> dict:
    """Execute only typed graphs and keep all admission failures in the denominator."""
    if "unsupported" in option:
        return {"issues": [option["unsupported"]], "work": None}
    model = graph.restore(t.brief, option["model"])
    if model.key != option["structure"]:
        raise ValueError("Changed graph")
    if t.measured.all():
        result = fit.train(t.brief, t.data, model, option["start"])
    else:
        result = sparse_fit(t, model, option["start"])
    work = result["work"]
    if work["local"] + work["rollout"] > fit.LIMIT:
        raise ValueError("Budget exceeded")
    return result
