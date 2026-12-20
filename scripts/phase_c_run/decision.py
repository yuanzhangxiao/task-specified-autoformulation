"""One task, one ordered numerical recommendation, one report per model."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import prepare
from scripts.graph_gains import driver
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.orion_unified import api

from . import cohort, evidence, realize, widen


def identity() -> dict:
    return {
        "version": "full-training-decision-1",
        "pool": cohort.identity(),
        "numerical": realize.identity(),
        "evidence": evidence.identity(),
        "driver": content_hash(Path(__file__).read_text()),
    }


def order(
    base: list[str], review: dict, calibration: str | None, expanded: str | None
) -> list[str]:
    """Order by protected improvements. A request cannot promote a different model."""
    names = base.copy()
    if not names or names[-1] != "persistence":
        raise ValueError("No numerical fallback")
    if review["review"]["accept"]:
        name = review["name"]
        if not name or name in names:
            raise ValueError("Unclear graph choice")
        names.insert(0, name)
    if calibration:
        if names[0] != "compact":
            raise ValueError("Only the selected additive response may change")
        names.insert(0, realize.GAIN)
    if expanded and expanded != "parent":
        if names[0] != "cycle":
            raise ValueError("Only the selected loop may expand")
        names.insert(0, realize.LOOP)
    if len(names) != len(set(names)):
        raise ValueError("Duplicated method")
    return names


def _review(initial: Path, bundle: tuple) -> tuple[dict, dict | None]:
    check, gains = driver.record(initial, bundle, train=False)
    saved = sealed_read(initial / driver.FOLDER / "decision.json")
    if saved != {**check, "artifact_sha256": content_hash(check)}:
        raise ValueError("Changed input protection")
    return saved, gains


def _roster(
    bundle: tuple, methods: list[str], gains: dict | None, extension: dict
) -> dict:
    records = {
        k: api.export(bundle, k)
        for k in methods
        if k not in (realize.LOOP, realize.GAIN)
    }
    if realize.GAIN in methods:
        records[realize.GAIN] = realize.gain(records["compact"], gains)
    if realize.LOOP in methods:
        records[realize.LOOP] = realize.loop(records["cycle"], extension)
    return records


def _design(base: dict) -> dict:
    fit = base["ctx"]["fit"]
    return {
        "space": fit["design"],
        "coverage": fit["coverage"],
        "span": {
            role: {
                k: v.tolist() if k in {"origin", "scale", "basis"} else v
                for k, v in info.items()
            }
            for role, info in base["ctx"]["span"].items()
        },
    }


def traces(
    base: dict, initial: dict, choice: dict, calibration: dict, extension: dict
) -> dict:
    """Keep decisions and risks without transferring one model's scientific claims."""
    d = base["decision"]
    return {
        "initial": {
            k: initial.get(k)
            for k in (
                "route",
                "reason",
                "engine",
                "action",
                "guard_reasons",
                "scientific_review",
                "artifact_sha256",
            )
        },
        "panel": {k: d.get(k) for k in ("order", "repair", "oscillator", "roles")},
        "comparison": {
            "name": choice["name"],
            "review": choice["review"],
            "receipt": choice["artifact_sha256"],
        },
        "intervention": calibration["choice"]
        | {"receipt": calibration["artifact_sha256"]},
        "expansion": {
            k: extension.get(k)
            for k in ("reason", "before_return", "selected", "order", "artifact_sha256")
        },
    }


def finalize(root: Path, initial: Path, expected: dict, workers: int = 1) -> dict:
    """Bind the complete public input to the numerical portfolio and its audits."""
    with _lock(root):
        code = identity()
        bundle = driver.parent(initial)
        base, _, choice = bundle
        saved, fitted = _review(initial, bundle)
        if expected != {
            "parent": choice["artifact_sha256"],
            "gains": saved["artifact_sha256"],
        }:
            raise ValueError("Inconsistent cohort or request")
        prompt, rows, _, first = prepare.source(initial / "panel/base")
        tag = content_hash([prompt, rows])
        if (
            tag != choice["public"]
            or first["artifact_sha256"] != base["decision"]["scientific_report"]
        ):
            raise ValueError("Training source or original evidence mismatch")
        pin = locks.pin(root, {"public": tag, "parent": expected}, code)
        expanded = widen.review(
            root / "expansion", initial, bundle, prompt, rows, workers
        )
        names = order(
            base["decision"]["order"],
            choice,
            saved["choice"]["use"],
            expanded["selected"],
        )
        records = _roster(bundle, names, fitted, expanded)
        logical = locks.stage(
            root, "constraints", pin, lambda: evidence.constraints(prompt, rows)
        )
        reviews = {}
        index = {}
        for name, model in records.items():
            realize.graph(model)
            path = root / "models" / (name + ".json")
            backup = {k: v for k, v in model.items() if k != "artifact_sha256"}
            if sealed_write(path, backup) != model:
                raise ValueError("Noncanonical model export")
            index[name] = model["artifact_sha256"]
            reviews[name] = evidence.audit(logical, model)
        if code != identity():
            raise ValueError("Construction sources changed")
        return sealed_write(
            root / "recommendation.json",
            locks.plain(
                {
                    "plan": pin,
                    "training_only": True,
                    "public": tag,
                    "events": [r["trajectory_id"] for r in rows],
                    "order": names,
                    "models": index,
                    "design": _design(base),
                    "reviews": reviews,
                    "constraints": content_hash(logical),
                    "choices": traces(base, first, choice, saved, expanded),
                }
            ),
        )


def load(root: Path, expected: str | None = None) -> tuple[dict, dict]:
    """Verify a portable directory without access to training files or outcomes."""
    plan = sealed_read(root / "plan.json")
    pin = cold.check_plan(root, plan["config"], identity())
    decision = sealed_read(root / "recommendation.json")
    ids = decision["models"]
    if (
        decision["plan"] != pin
        or not decision["training_only"]
        or (expected is not None and decision["artifact_sha256"] != expected)
        or decision["public"] != plan["config"]["public"]
        or len(ids) != len(decision["order"])
        or set(ids) != set(decision["order"])
        or not ids
        or decision["order"][-1] != "persistence"
    ):
        raise ValueError("Unverified model decision")
    constraints = sealed_read(root / "constraints.json")
    if (
        constraints["plan"] != pin
        or content_hash(constraints["value"]) != decision["constraints"]
    ):
        raise ValueError("Changed assessment inputs")
    records = {}
    for name in decision["order"]:
        if not name.isidentifier():
            raise ValueError("Invalid model key")
        m = sealed_read(root / "models" / (name + ".json"))
        realize.graph(m)
        if (
            m["artifact_sha256"] != ids[name]
            or m["method"] != name
            or evidence.audit(constraints["value"], m) != decision["reviews"][name]
        ):
            raise ValueError("Changed model or assessment")
        records[name] = m
    return decision, records
