"""Reconstruct what declared and active dependencies can see, without a fit."""

from __future__ import annotations

from collections import Counter
from math import fsum, isclose

import numpy as np

from scripts.discovery_llm import protocol as p
from scripts.function_revision.screen import margin
from scripts.independent_verifier.training import Training

from .equality import blocks, projection
from .supports import Catalogue


def edges(model: dict) -> set[tuple[str, str]]:
    """Process incidence, deliberately including currently inactive factors."""
    return {
        (s, t[1:])
        for flow in model["flows"]
        for s in flow["factors"]
        for t in flow["effects"]
    }


def cone(edge: set[tuple[str, str]], target: str) -> set[str]:
    """Explore backwards through measured and hidden vertices, including loops."""
    ancestors = {target}
    todo = [target]
    while todo:
        head = todo.pop()
        for source, dest in edge:
            if head == dest and source not in ancestors:
                ancestors.add(source)
                todo.append(source)
    return ancestors


def active(result: dict) -> set[tuple[str, str]]:
    return {(e["source"], e["target"]) for e in result["edges"] if e["active"]}


def realized(point: dict) -> str:
    """Ignore names of runs, budgets and votes. Preserve order and fitted numbers."""
    return p.digest(
        [
            point.get("model"),
            point.get("readout"),
            point.get("addition"),
            point["result"]["theta"],
        ]
    )


class Histories:
    """Compute each distinct visible history partition only once per training packet."""

    def __init__(self, t: Training):
        task = t.brief.task
        if (
            t.noisy
            or not t.measured.all()
            or task.initialization != "common_hidden_preparation"
            or task.interpolation != "piecewise_linear"
            or task.parameters != "shared"
        ):
            raise ValueError("Need complete, clean, shared, piecewise-linear training")
        self.t = t
        self.catalogue = Catalogue.from_training(t)
        self.history_checks = {}
        self.roles = t.brief.keys
        self.roles_in = frozenset(
            u for u in t.brief.u if self.roles[u] not in t.rows[0]["covariates"]
        )
        self.cache = {}
        self.scale = {}
        self.mean_loss = {}
        for a in t.brief.y:
            name = self.roles[a]
            ys = [np.asarray(row["targets"][name]) for row in t.rows]
            pooled = np.concatenate(ys)
            self.scale[a] = float(np.std(pooled))
            if self.scale[a] != t.data.info["sd"][name]:
                raise ValueError("Mismatched target scale")
            self.mean_loss[a] = float(
                np.mean(
                    [
                        np.mean(((v[1:] - pooled.mean()) / self.scale[a]) ** 2)
                        for v in ys
                    ]
                )
            )

    def project(self, target: str, visible: frozenset[str]):
        key = target, visible
        if key not in self.cache:

            def names(group):
                return {self.roles[v] for v in group}

            cells = blocks(
                self.t.rows, self.roles[target], names(visible), names(self.roles_in)
            )
            self.cache[key] = projection(cells, self.scale[target])
        return self.cache[key]

    def support(self, target: str, ancestors: set[str]):
        key = target, self.roles_in & ancestors
        if key not in self.history_checks:
            verdict = self.catalogue.check(*key)
            peak = self.project(*key)["peak_sd"]
            if (verdict["status"] == "contradicted") != (peak / 2 > 0.01):
                raise ValueError("Old source test and maximum forced miss disagree")
            self.history_checks[key] = verdict
        return self.history_checks[key]

    def measure(self, point: dict | None) -> dict:
        """Thresholds reproduce the separate old and recent decisions on one point."""
        if not point or "model" not in point:
            return {"status": "unavailable"}
        e = edges(point["model"])
        if point.get("addition") and any(
            (a["name"], point["addition"]["target"]) not in e
            for a in point["addition"]["axes"]
        ):
            raise ValueError("A fitted function changed structural reachability")
        result = point["result"]
        loss = result["loss"]
        by_target = {}
        roots = {}
        candidates = []
        for target in self.t.brief.y:
            declared = cone(e, target)
            roots[target] = self.support(target, declared)
            by_target[target] = self.project(target, self.roles_in & declared)
            effective = cone(active(result), target)
            for u in sorted(self.roles_in):
                one = self.project(target, self.roles_in - {u})
                if (
                    u not in declared
                    and one["bound"] > by_target[target]["bound"] + 1e-10
                ):
                    raise ValueError("Single omission stronger than full graph")
                if one["bound"] > margin(loss):
                    candidates.append(
                        {
                            "input": u,
                            "target": target,
                            "missing": u not in declared,
                            "inactive": u not in effective,
                            **one,
                        }
                    )
        floor = fsum(d["bound"] for d in by_target.values())
        if floor > loss + max(1e-10, 1e-9 * loss):
            raise ValueError("Loss below structural bound")
        return {
            "status": "checked",
            "loss": loss,
            "model": realized(point),
            "floor": floor,
            "old_supports": roots,
            "old_mean": floor > 0.10,
            "old_point": any(r["peak_sd"] / 2 > 0.01 for r in by_target.values()),
            "material": any(c["missing"] for c in candidates),
            "inactive_only": any(
                c["inactive"] and not c["missing"] for c in candidates
            ),
            "addition": bool(point.get("addition")),
            "witnesses": candidates,
        }

    def queue(self, nominations: dict, pool: dict, focus: list[dict]) -> dict:
        """Do proposals or retained initial trials already include each needed path?

        A match here never promotes an option. Support refers to the recorded
        reading. An unconnected estimate is not a lower bound for a refit on a
        declared graph that can reactivate the coefficient.
        """
        if nominations.keys() != pool["costs"].keys():
            raise ValueError("Missing starts")
        counts = Counter()
        best = {}
        seen = set()
        for slot, item in sorted(nominations.items()):
            cost = pool["costs"][slot]
            counts["charged"] += 1
            if "model" not in item:
                counts["readout"] += 1
                continue
            model = item["model"]
            d = edges(model)
            floor = fsum(
                self.project(y, self.roles_in & cone(d, y))["bound"]
                for y in self.t.brief.y
            )
            old = [self.support(y, cone(d, y)) for y in self.t.brief.y]
            failed = any(s["status"] == "contradicted" for s in old)
            counts["legacy_contradiction"] += int(failed)
            counts["legacy_conflict_calls"] += cost["calls"] * int(failed)
            counts["positive"] += int(floor > 1e-11)
            counts["over_old_limit"] += int(floor > 0.10)
            counts["charged_calls"] += cost["calls"]
            if cost["stamp"] not in seen:
                counts["unique"] += 1
                counts["unique_conflict"] += int(failed)
                counts["unique_conflict_calls"] += cost["calls"] * int(failed)
                counts["unique_calls"] += cost["calls"]
                seen.add(cost["stamp"])

            def covers(graph):
                return all(v["input"] in cone(graph, v["target"]) for v in focus)

            route = bool(focus) and covers(d)
            if route:
                counts["declared"] += 1
            if cost["issues"]:
                continue
            if floor > cost["loss"] + 1e-9:
                raise ValueError("Initial loss below bound")
            counts["qualified"] += 1
            if not route:
                continue
            counts["declared_qualified"] += 1
            if slot not in pool["trials"]:
                continue
            trial = pool["trials"][slot]
            if trial["option"]["model"] != model:
                raise ValueError("Different initial graph")
            if not covers(active(trial["result"])):
                continue
            counts["active_qualified"] += 1
            if cost["assessment"] == "supported":
                counts["active_supported"] += 1
                best[slot] = trial["result"]["loss"]
        return {
            "counts": dict(counts),
            "best_supported_active": min(best.values(), default=None),
        }


def agree(bound: dict, raw: dict) -> None:
    """Compare independent weighted projection with the recorded routing inputs."""
    if not isclose(bound["floor"], raw["bound"], abs_tol=1e-12, rel_tol=1e-10) or bound[
        "material"
    ] != bool(raw["witnesses"]):
        raise ValueError("Projection differs from routing evidence")
