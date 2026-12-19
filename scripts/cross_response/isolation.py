"""Structural and numerical checks for leaving all other predictions untouched."""

from __future__ import annotations

from autoformalism.staged_topology import content_hash

from . import structure


def signature(model: dict, output: str) -> str:
    """Bind the entire upstream dynamical system, including inactive gains."""
    spec = model["spec"]
    g, f = spec["graph"], spec["formula"]
    if output not in model["contract"]["targets"]:
        raise ValueError("Unknown measured output")
    nodes = {}
    agenda = [output]
    while agenda:
        node = agenda.pop()
        if node in nodes or node not in g["sources"]:
            continue
        rule = g["initializers"].get(node)
        nodes[node] = {
            "kind": g["variable_types"][node],
            "sources": sorted(g["sources"][node]),
            "equation": f["equations"][node],
            "rule": rule,
            "initial": f["initializers"].get(node),
        }
        agenda.extend(g["sources"][node])
        if rule:
            agenda.extend(rule.get("state_initials", []))
    names = structure.ancestry(spec, output)
    args = {k: model["fit"]["parameters"][k] for k in sorted(names)}
    return content_hash(
        [nodes, args, model["layout"], model["contract"], model["fit"]["rk4_substeps"]]
    )


def verify(parent: dict, trial: dict, report: dict, target: str) -> dict:
    """Require equality of protected formulas and all sampled numerical predictions."""
    structure.verify(parent)
    structure.verify(trial)
    outputs = set(parent["contract"]["targets"])
    if target not in outputs or trial["contract"] != parent["contract"]:
        raise ValueError("Different outputs")
    same = {}
    for n in sorted(outputs - {target}):
        old, new = signature(parent, n), signature(trial, n)
        change = report.get("max_abs_change", {}).get(n)
        same[n] = {
            "before": old,
            "after": new,
            "maximum_change": change,
            "passed": old == new and change == 0.0,
        }
    return {"other_outputs": same, "passed": all(v["passed"] for v in same.values())}


def unchanged_except(parent: dict, trial: dict, permitted: list[str]) -> bool:
    """A solver must not introduce a new coefficient or change any equation."""
    old, new = parent["fit"]["parameters"], trial["fit"]["parameters"]
    return (
        trial["spec"] == parent["spec"]
        and set(old) == set(new)
        and set(permitted) <= set(old)
        and all(old[k] == new[k] for k in set(old) - set(permitted))
    )


def record(parent: dict, item: dict, target: str) -> dict:
    """Compute a second independent eligibility flag without changing the original."""
    check = verify(parent, item["model"], item["audit"], target)
    audit = dict(item["audit"])
    if not check["passed"]:
        audit.update(
            eligible=False,
            reasons=sorted(set(audit["reasons"] + ["other output changed"])),
        )
    return item | {"audit": audit, "exact": check}
