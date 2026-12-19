"""Bound independent local corrections of the locked pipeline's training warnings.

Each scalar output reading is a row. Each declared parameter is a column.
A path permits a nonzero entry in their Jacobian, even if currently inactive.
The matching is an upper bound. The code never edits, refits or scores a model.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import coupled_blocks, equation_scopes
from autoformalism.research.structural_span import Family
from autoformalism.staged_topology import content_hash
from scripts import load_feedback_fit
from scripts import run_adaptive_rehearsal as archive


def reach(spec: dict, fit: dict) -> dict[str, list[str]]:
    """Propagate initialization dependencies first, then all declared ODE paths."""
    family = coupled_blocks._verified(spec, fit, sorted(fit["parameters"]))
    return declared_reach(family, spec["graph"]["sources"])


def declared_reach(family: Family, sources: dict) -> dict[str, list[str]]:
    """Include inactive dependencies even when screening an unfitted start."""
    keys = set(family.parameters)
    initial: dict[str, set[str]] = {}
    for state in family.initial_order:
        initial[state] = set()
        if state in family.initial:
            initial[state].update(coupled_blocks._names(family.initial[state]) & keys)
            for source in family.rules[state].get("state_initials", ()):
                initial[state].update(initial[source])
    paths = equation_scopes._paths(sources)
    result = {key: set() for key in keys}
    for name, expression in family.equations.items():
        owners = (coupled_blocks._names(expression) & keys) | initial.get(name, set())
        for key in owners:
            result[key].update(set(family.targets) & paths[name].keys())
    return {k: sorted(result[k]) for k in sorted(result)}


def certificate(edges: list[list[str]]) -> dict:
    """Find a maximum matching and a set of rows witnessing the exact deficit."""
    owner: dict[str, int] = {}

    def augment(row: int, seen: set[str]) -> bool:
        # Each recursive descent needs a new parameter. The formula caps those.
        for key in edges[row]:
            if key in seen:
                continue
            seen.add(key)
            if key not in owner or augment(owner[key], seen):
                owner[key] = row
                return True
        return False

    for i in range(len(edges)):
        augment(i, set())
    # From unmatched rows follow row -> neighbor -> matched owner. Every
    # neighbor must be matched, or there would still be an augmenting path.
    rows = set(range(len(edges))) - set(owner.values())
    frontier = list(rows)
    neighbors: set[str] = set()
    while frontier:
        for key in edges[frontier.pop()]:
            neighbors.add(key)
            if owner[key] not in rows:
                rows.add(owner[key])
                frontier.append(owner[key])
    deficit = len(edges) - len(owner)
    if len(rows) - len(neighbors) != deficit or len(set(owner.values())) != len(owner):
        raise ValueError("Invalid matching certificate")
    return {
        "rank_upper_bound": len(owner),
        "deficit": deficit,
        "matched_row_by_parameter": owner,
        "witness_rows": sorted(rows),
        "witness_parameters": sorted(neighbors),
    }


def analyze(choice: dict, events: list[str]) -> dict:
    """Use only recurring warnings of the selected fit, at fixed observation indices."""
    model = choice["model"]
    result = {"route": choice["route"], "reason": choice.get("reason")}
    if model is None:
        return result
    if (
        model["artifact_sha256"]
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
        or model["status"] != "selected"
        or set(model["contract"]["targets"]) != model["fit"]["scales"].keys()
    ):
        raise ValueError("Unbound selected model")

    outputs = reach(model["spec"], model["fit"])
    warnings = []
    if choice["route"] == "warning":
        if choice.get("recovered"):
            warnings = choice["warnings"]
        else:
            selected = [r for r in choice["checked"] if r["id"] == model["id"]]
            if len(selected) != 1 or selected[0]["failures"]:
                raise ValueError("Missing selected warning record")
            warnings = selected[0]["warnings"]
        if not warnings:
            raise ValueError("Empty warning record")
    # Several names for the same extremum still refer to one scalar reading.
    targets = sorted(model["fit"]["scales"])
    locations = set()
    for warning in warnings:
        y, e, i = (warning[k] for k in ("target", "trajectory_id", "index"))
        if y not in targets or e not in events or type(i) is not int or i < 0:
            raise ValueError("Warning outside the fitting complement")
        locations.add((y, e, i))
    rows = sorted(locations)
    possible = {y: [k for k, v in outputs.items() if y in v] for y in targets}
    bound = certificate([possible[y] for y, _, _ in rows])
    return result | {
        "model": model["artifact_sha256"],
        "outputs_by_parameter": outputs,
        "rows": [list(r) for r in rows],
        "by_output": {
            y: {
                "readings": sum(r[0] == y for r in rows),
                "reachable_parameters": len(possible[y]),
                "isolated_parameters": [k for k, v in outputs.items() if v == [y]],
            }
            for y in targets
        },
        "witness_outputs": dict(Counter(rows[i][0] for i in bound["witness_rows"])),
        **bound,
    }


def run(root: Path, out: Path) -> dict:
    """Authenticate a paired archive without reloading the benchmark or its scores."""
    root, out = root.resolve(), out.resolve()
    if root.is_relative_to(out) or out.is_relative_to(root):
        raise ValueError("Use separate source and report directories")
    plan = sealed_read(root / "plan.json")
    lock = sealed_read(root / "locked.json")
    if (
        lock["plan"] != plan["artifact_sha256"]
        or set(lock["arms"]) != set(archive.ARMS)
        or plan.get("training_only") is not True
    ):
        raise ValueError("Expected a locked training comparison")
    choices = {}
    for arm in archive.ARMS:
        manifest, index = load_feedback_fit._index(root / arm)
        if (
            manifest["artifact_sha256"] != content_hash(archive._manifest(plan, arm))
            or lock["arms"][arm] != index["artifact_sha256"]
        ):
            raise ValueError("Changed training arm")
        choices[arm] = index["choices"]
    archive._paired(root, plan, choices)
    with _lock(out):
        binding = sealed_write(
            out / "plan.json",
            {
                "lock": lock["artifact_sha256"],
                "code": content_hash(Path(__file__).read_text()),
                "training_only": True,
                "post_selection_only": True,
            },
        )
        records = {}
        for arm, labels in choices.items():
            records[arm] = {}
            for label, digest in sorted(labels.items()):
                folder = root / arm / label
                choice = sealed_read(folder / "choice.json")
                cover = sealed_read(folder / "coverage.json")
                events = cover["input"]["events"]
                if (
                    choice["artifact_sha256"] != digest
                    or choice["coverage"] != cover["artifact_sha256"]
                    or set(events) & set(choice["omitted"])
                ):
                    raise ValueError("Changed fitting complement")
                record = sealed_write(
                    out / arm / label / "analysis.json",
                    {
                        "plan": binding["artifact_sha256"],
                        "choice": digest,
                        **analyze(choice, events),
                    },
                )
                records[arm][label] = {
                    "record": record["artifact_sha256"],
                    "route": record["route"],
                    "readings": len(record.get("rows", [])),
                    "rank_upper_bound": record.get("rank_upper_bound"),
                    "deficit": record.get("deficit"),
                    "witness_outputs": record.get("witness_outputs"),
                }
        return sealed_write(
            out / "summary.json", {"plan": binding["artifact_sha256"], "arms": records}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    print(run(args.root, args.out)["artifact_sha256"])
