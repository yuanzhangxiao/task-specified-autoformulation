"""Lower mathematical predicates to the two existing constructor interfaces.

Keep the graph implications of a public statement separate from the more
restrictive engineering choices used to construct one realization.
"""

from __future__ import annotations

from autoformalism.research.formal_task import (
    Balance,
    Feedback,
    Path,
    Removal,
    Storage,
    Task,
)


def _edge(index: int, source: str, target: str, kind: str) -> dict:
    return {
        "requirement_id": f"path_{index}",
        "kind": kind,
        "source": source,
        "target": target,
    }


def obligations(task: Task) -> dict:
    """Necessary graph implications only. Never guess an external input's recipient."""
    paths = []
    excluded = task.inputs("excluded")
    for i, m in enumerate(task.mechanisms, 1):
        if isinstance(m, Path):
            paths.append(_edge(i, m.source, m.target, m.kind))
        elif isinstance(m, Removal):
            paths.append(_edge(i, m.source, m.measured_rate or m.stock, "delayed_path"))
        elif isinstance(m, Feedback):
            paths.append(_edge(i, m.source, m.target, "memory"))
        elif isinstance(m, Storage):
            if m.upstream:
                paths.append(_edge(i, m.upstream.inflow, m.target, "delayed_path"))
            else:
                # Survey data for a disconnected store cannot convey an initial effect.
                local = {m.local.area, m.local.threshold, *m.context}
                excluded.extend(sorted(set(task.names("fixed_covariates")) - local))
    return task.roles | {
        "required_inputs": task.inputs("required"),
        "required_paths": paths,
        "excluded_sources": excluded,
    }


def _fresh(task: Task, stem: str) -> str:
    reserved = {c.name for c in task.channels}
    while stem in reserved:
        stem += "_"
    return stem


def _storage(c: dict, task: Task, m: Storage) -> None:
    sink = dict(m.local.model_dump(), level=m.target, initial=m.target)
    if not m.upstream:
        c.update(mode="isolated", isolated_store=sink)
    else:
        source = dict(m.upstream.model_dump(), level=_fresh(task, "upstreamLevel"))
        c.update(
            mode="transfer",
            balance={"source": source, "sink": sink, "context": m.context},
        )


def _removal(c: dict, task: Task, m: Removal, rid: str) -> None:
    """Use the supplied contribution as an offset only in the working family."""
    c["assumptions"].append(
        "Use the indicated auxiliary as an additive component of the removal."
    )
    if m.measured_rate is not None:
        component = f"composition_{m.baseline}_{m.measured_rate}"
        c["requirements"].append(
            {"id": component, "text": "Working hypothesis of an additive component."}
        )
        c["required_paths"].append(
            {
                "requirement_id": component,
                "source": m.baseline,
                "target": m.measured_rate,
                "kind": "path",
            }
        )
    else:
        c["removal"] = {
            "id": rid,
            "driver": m.source,
            "stock": m.stock,
            "name": _fresh(task, "latentLoss"),
            "baseline": m.baseline,
        }


def construction(task: Task) -> dict | None:
    """Build the bound-role search contract, independent of variant and prose."""
    if task.unassigned:
        return None
    facts = obligations(task)
    # The storage adapter handles the source state and the two fluxes jointly.
    # Exclusions on fixed context are enforced by the isolated-store adapter.
    paths = [
        p
        for p in facts["required_paths"]
        if not isinstance(task.mechanisms[0], Storage)
    ]
    c = task.roles | {
        "mode": "system",
        "thermal": None,
        "balance": None,
        "removal": None,
        "initialization_mode": task.initialization,
        "required_paths": paths,
        "required_inputs": facts["required_inputs"],
        "forbidden_inputs": task.inputs("excluded"),
        "target_domains": task.domains,
        "requirements": [],
        "directions": [],
        "assumptions": [],
        "input_evidence": "Formal external-input permissions",
        "units": {v.name: v.unit for v in task.channels},
        "domain_evidence": dict.fromkeys(task.domains, "Formal target domain"),
    }
    for p in paths:
        if p["kind"] == "memory":
            p["kind"] = "delayed_path"
            c["assumptions"].append(
                "Realize input memory by a separate differential intermediate."
            )
    for i, m in enumerate(task.mechanisms, 1):
        rid = f"path_{i}"
        c["requirements"].append({"id": rid, "text": m.model_dump_json()})
        if isinstance(m, Storage):
            _storage(c, task, m)
        elif isinstance(m, Balance) and (a := m.roles):
            # The existing scalar adapter uses these internal role names.
            c.update(
                mode="scalar",
                thermal={
                    "target": m.target,
                    "transport": a.transport,
                    "reaction": a.source_driver,
                    "jacket": a.exchange_driver,
                    "reaction_aux": a.source_auxiliary,
                    "jacket_aux": a.exchange_auxiliary,
                },
            )
        elif isinstance(m, Removal):
            _removal(c, task, m, rid)
    return c


def projection(task: Task) -> dict:
    """Use the existing free assignment search where no port binding was stated."""
    if not task.unassigned:
        return {"contract": None, "reason": "Handled by the bound-role constructor"}
    m = task.mechanisms[0]
    if isinstance(m, Balance):
        family = "balance"
        atoms = ["balance", "exchange", "source", "transport"]
    elif isinstance(m, Feedback):
        family = "feedback"
        atoms = [
            "coupling",
            "driver",
            "feedback",
            "memory",
            "nonlinear",
            "output",
            "persistent",
        ]
    else:
        raise ValueError("Unsupported unbound mechanism")
    return {
        "contract": {
            "family": family,
            "target": m.target,
            "drivers": task.inputs("required"),
            "auxiliaries": task.names("auxiliaries"),
            "evidence": [{"text": m.model_dump_json(), "atoms": atoms}],
            "preparation": "shared_initial_hidden_measured_output",
            "interpolation": task.interpolation,
            "assessment": "hypothesis_only",
        }
    }
