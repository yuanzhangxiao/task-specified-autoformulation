"""Produce a human-readable register of the exact inputs used in a rehearsal."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from autoformalism.research import formal_task
from autoformalism.staged_topology import content_hash
from scripts.graph_release import release


def _predicate(m: formal_task.Mechanism) -> str:
    if isinstance(m, formal_task.Path):
        extra = {
            "path": "A direct or indirect path is sufficient.",
            "memory": "The path needs memory, which can include the endpoint.",
            "delayed_path": "The path needs a separate dynamic intermediate.",
        }[m.kind]
        return f"`{m.source}` must reach `{m.target}`. {extra}"
    if isinstance(m, formal_task.Removal):
        dest = (
            f"the measured loss `{m.measured_rate}`"
            if m.measured_rate
            else f"an unobserved loss from `{m.stock}`"
        )
        return (
            f"`{m.source}` regulates a component of {dest} with a delay. "
            f"The observed `{m.baseline}` is available as a possible baseline."
        )
    if isinstance(m, formal_task.Feedback):
        return (
            f"`{m.source}` must reach `{m.target}` with memory, "
            "persistent internal coupling and nonlinear feedback."
        )
    if isinstance(m, formal_task.Balance):
        roles = m.roles
        binding = (
            f"Use `{roles.transport}` for transport, `{roles.source_driver}` "
            f"for the source and `{roles.exchange_driver}` for exchange."
            if roles
            else "The assignment of external signals to processes is open."
        )
        return (
            f"Balance `{m.target}` with transport, an internal source and "
            f"exchange. {binding}"
        )
    if isinstance(m, formal_task.Storage):
        note = (
            f"Upstream inflow `{m.upstream.inflow}` affects the upstream level "
            f"from the start `{m.upstream.initial}`. The upstream outlet and "
            "downstream transfer must carry equal volume."
            if m.upstream
            else "Only local storage participates."
        )
        return (
            f"Accumulate `{m.local.inflow}` in `{m.target}` with area "
            f"`{m.local.area}` and outlet threshold `{m.local.threshold}`. {note}"
        )
    raise ValueError("Unknown public predicate")


def _signals(task: formal_task.Task) -> list[str]:
    out = ["| Symbol | Status | Unit | Constraint |", "|---|---|---|---|"]
    for v in task.channels:
        status = v.role.replace("_", " ")
        condition = v.use or v.domain
        unit = v.unit.replace("|", "\\|") or "—"
        out.append(f"| `{v.name}` | {status} | {unit} | {condition} |")
    return out


def render(compiled: Path, review: dict) -> str:
    """Read compiled tasks directly. No model, forecast or scoring input is used."""
    groups = defaultdict(list)
    for k, v in review["tasks"].items():
        groups[v["semantics"]].append(k)
    if len(groups) != review["semantics"]:
        raise ValueError("Different formal task count")
    doc = [
        "# Formal task register",
        "",
        f"{len(review['tasks'])} variants use {review['documents']} public documents "
        f"and {len(groups)} distinct formal interpretations. Presentations with "
        "the same requirements are listed together.",
        "",
        "## Shared forecasting conditions",
        "",
        "Use all training events. Estimate shared coefficients. For a new event, "
        "use only initial target observations, fixed quantities and the supplied "
        "input and auxiliary histories. Use piecewise linear interpolation. "
        "A required command must influence some target. Its destination stays "
        "open unless specified. A common hidden preparation rules out a private "
        "hidden start fitted to each event. A shared causal initialization can "
        "use known quantities at the start through a common map. No measurement "
        "error distribution is supplied.",
        "",
        "The public requirements and working assumptions are separate. A "
        "structural route can be necessary without specifying an input's "
        "quantitative effect. The public sources are indexed by digest in "
        "the JSON catalog. Line numbers refer to the original public documents.",
    ]
    for i, (meaning, keys) in enumerate(groups.items(), 1):
        specs = [review["tasks"][k] for k in keys]
        source = {}
        first = None
        for k, spec in zip(keys, specs, strict=True):
            text, data = release.packet(compiled / k)
            task = formal_task.decode(text, data)
            if (
                content_hash([text, data]) != spec["public"]
                or content_hash(task.model_dump()) != meaning
                or (first is not None and task != first)
            ):
                raise ValueError("Different compiled task")
            first = task
            source[spec["source_sha256"]] = spec
        doc.extend(
            [
                "",
                f"## {i:02d} · "
                + ", ".join(m.kind.replace("_", " ") for m in task.mechanisms),
                "",
            ]
        )
        doc.extend(f"* `{k}`" for k in keys)
        doc.extend(
            [
                "",
                *_signals(task),
                "",
                f"Initialization uses {task.initialization.replace('_', ' ')}.",
                "",
            ]
        )
        doc.extend(f"* {_predicate(m)}" for m in task.mechanisms)
        notes = list(dict.fromkeys(s["review"] for s in specs))
        doc.extend(["", "### Interpretation", "", *notes, ""])
        assumptions = list(dict.fromkeys(v for s in specs for v in s["assumptions"]))
        if assumptions:
            doc.extend(
                ["### Additional assumptions in the search", "", *assumptions, ""]
            )
        for digest, spec in source.items():
            refs = ". ".join(
                f"{k.capitalize()} lines " + ", ".join(map(str, v))
                for k, v in spec["citations"].items()
            )
            doc.append(f"* Document `{digest[:12]}`. {refs}.")
    return "\n".join(doc) + "\n"
