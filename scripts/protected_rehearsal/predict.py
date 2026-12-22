"""Run a particular sealed recommendation using only its permitted schedule."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, records, review, system
from scripts.forecast_all import issue
from scripts.graph_release import guard_replay, locks
from scripts.phase_c_run import decision, evidence, rollout
from scripts.shape_screen import flow, kernels, typed

from . import run, wiring

FORMAT = "public-protected-revision-1"


def implementation() -> str:
    """Bind replay directly. The base loader verifies its own source and runtime."""
    return content_hash(
        {
            "forecast": content_hash(Path(__file__).read_text()),
            "dependencies": records.sources(
                "numeric", "inherited", "review", "system", "operators"
            ),
            "components": {
                m.__name__: content_hash(Path(m.__file__).read_text())
                for m in (
                    wiring,
                    flow,
                    kernels,
                    typed,
                    evidence,
                    issue,
                    guard_replay,
                    rollout,
                )
            },
        }
    )


def rule(value: dict, stage: str) -> dict | None:
    """Remove fitting and selection arrays. Retain the exact intervention route."""
    if stage not in run.STAGES:
        raise ValueError("Unknown decision stage")
    if value["status"] == "unchanged":
        return None
    item = value["stages"][stage]
    route = item.get("route")
    return {
        "choice": item["id"],
        "model": item["model"],
        "route": route,
        "target": value["recovery"]["focus"]["target"] if route else None,
        "parts": value["grid"]["fine"],
    }


def recipe(value: dict, original: dict, sd: dict) -> dict:
    """The original serialized fallback order is fixed before the first prediction."""
    if (
        value["public"] != original["public"]
        or original["reviews"][original["order"][0]] != value["original_graph"]
    ):
        raise ValueError("Recommendation belongs to another parent")
    return {
        "format": FORMAT,
        "implementation": implementation(),
        "revision": value["artifact_sha256"],
        "base": original["artifact_sha256"],
        "primary": rule(value, "final"),
        "graph": value["final_graph"],
        "scales": sd,
    }


def load(directory: Path, expected: str):
    """Fail before numerical fallback on a corrupt model or revision record."""
    saved = sealed_read(directory / "selection.json")
    if (
        saved["artifact_sha256"] != expected
        or saved["format"] != FORMAT
        or saved["implementation"] != implementation()
    ):
        raise ValueError("Unrecognized protected selection")
    item, models = decision.load(directory / "base", saved["base"])
    proof = sealed_read(directory / "base" / "constraints.json")["value"]
    return saved, item, models, proof


def bind(record: dict, settings: dict, proof: dict, events: list[dict]):
    """Restore a coupled numerical system and verify the extended graph."""
    parts = settings["parts"]
    if type(parts) is not int or parts not in (2, 4, 8, 16, 32, 64) or not events:
        raise ValueError("Bad grid or empty prediction request")
    team = system.System.load(record, events)
    model, route = settings["model"], settings["route"]
    if route is not None:
        graph = wiring.admissible(team, record, proof, route, settings["target"])
        n = len(team.law.point)
        team = wiring.extend(
            team, events, route, model["point"][n : n + wiring.size(route["kind"])]
        )
    else:
        graph = evidence.audit(proof, record)
    check = team.structural(model)
    n = len(team.law.point)
    if (
        not check["eligible"]
        or not check["support"]
        or any(g == 0 for g in model["point"][n:])
    ):
        raise ValueError("Graph or numerical eligibility changed")
    return team, graph


def simulate(record, team, settings, events, sd):
    """A failed numerical check never consults a future measurement."""
    scale = np.asarray([sd[t] for t in team.law.targets])
    if not np.isfinite(scale).all() or np.min(scale) <= 0:
        raise ValueError("Unusable training scales")
    m, n = settings["model"], settings["parts"]
    coarse = numeric.replay(team, m, n // 2)
    fine = numeric.replay(team, m, n)
    gap = float(np.max(abs(fine.y - coarse.y) / scale))
    if not math.isfinite(gap) or gap > 1e-5:
        raise ArithmeticError("Integration unresolved on the requested grid")
    for sample in (coarse, fine):
        issues = review.domains(record, team, m, sample)
        if issues:
            raise ArithmeticError(", ".join(issues))
    curves = review.split(events, team.law.targets, fine.y)
    for event, y in zip(events, curves, strict=True):
        for name in record["measured_starts"]:
            if not math.isclose(
                y[name][0], event["initial"][name], abs_tol=1e-9, rel_tol=1e-10
            ):
                raise ArithmeticError("Measured start changed")
        for name, values in y.items():
            try:
                guard_replay.validate(values, record["domains"].get(name, "unassessed"))
            except ValueError as exc:
                raise ArithmeticError("Invalid output") from exc
    return curves, gap


def one(saved: dict, item: dict, models: dict, proof: dict, event: dict) -> dict:
    record = models[item["order"][0]]
    issue.validate(record["layout"], event)
    for k, v in event["initial"].items():
        guard_replay.validate([v], record["domains"].get(k, "unassessed"))
    primary = saved["primary"]
    failure = None
    if primary is not None:
        team, graph = bind(record, primary, proof, [event])
        if graph != saved["graph"]:
            raise ValueError("Restored graph differs")
        try:
            (curve,), gap = simulate(record, team, primary, [event], saved["scales"])
        except (ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
            failure = str(exc)
        else:
            return {
                "design": content_hash(event),
                "predicted": curve,
                "primary": primary["choice"],
                "model": content_hash(primary),
                "fallback": False,
                "review": graph,
                "flags": rollout._flags(item["design"], event),
                "gap": gap,
            }
    prior = rollout.route(item, models, event)
    attempts = prior.pop("attempts")
    which = prior["method"]
    return prior | {
        "primary": None,
        "fallback": bool(primary) or prior["fallback"],
        "failure": failure,
        "predicted": attempts[which]["predicted"],
        "review": item["reviews"][which],
    }


def predict(directory: Path, expected: str, events: list[dict]) -> dict:
    if not isinstance(events, list) or not events:
        raise ValueError("Supply at least one event")
    choice = load(directory, expected)
    rows = [one(*choice, r) for r in events]
    return locks.plain({"selection": expected, "predictions": rows})
