"""Recover eligible terminal equations from a portable rehearsal with their data."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import candidate_fitting as fit
from autoformalism.research import prose_reader
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import orion_signed_engine as signed
from scripts.graph_release import release
from scripts.orion_unified import integrated
from scripts.phase_c_run import decision

from . import tangent


def engine(case: dict, spec: dict, parts: int = 2):
    """Use the previously declared target domains, including unrestricted outputs."""
    c, t = case["contract"], case["rows"]
    factory = (
        signed.Engine if signed.FREE in c["target_domains"].values() else fit._Engine
    )
    e = factory(c, spec, t, fit.analyze_support(c, spec, t), 100)
    e.guarded = True
    e.set_resolution(parts)
    return e


def intake(model: dict, text: str, rows: list[dict]) -> tuple[str, dict | None]:
    """Do not infer editable structure from task names or the magnitude of an error."""
    pack = model["equations"]
    if len(model["layout"]["initial"]) != 1:
        return "multiple targets", None
    if "variables" not in pack:
        return "different graph representation", None
    if model["layout"]["covariates"]:
        return "fixed context requires separate checks", None
    (y,) = model["layout"]["initial"]
    data = integrated.extract(model["method"], model["model"])
    spec = deepcopy(data["spec"])
    if not tangent.eligible(spec, y):
        return "no terminal differential output with self dependence", None
    reading = prose_reader.incumbent(text, rows)
    if reading is None:
        return "no complete contract", None
    c = reading[1]
    if (
        c != data.get("contract", c)
        or set(c["targets"]) != {y}
        or c.get("target_domains") != model["domains"]
        or c["target_domains"][y] not in ("positive", "nonnegative", signed.FREE)
    ):
        return "contract mismatch", None
    if (
        c.get("balance")
        or c.get("removal")
        or spec["evidence"].get("transfer")
        or spec["evidence"].get("offsets")
    ):
        return "specific balance constraints", None
    t = solver._rows(rows, "train")
    if np.ptp([v for r in t for v in r.targets[y]]) == 0:
        return "constant output", None
    spec["formula"]["parameters"] = model["parameters"].copy()
    spec.pop("initial_nmse", None)
    graph = spec["graph"]
    solver.validate_formula(graph, spec["formula"])
    active = solver._effective_sources(graph, spec["formula"], model["parameters"])
    if y not in active[y]:
        return "inactive self dependence", None
    case = {
        "parent": model["artifact_sha256"],
        "target": y,
        "contract": c,
        "spec": spec,
        "drivers": sorted(active[y]),
        "rows": rows,
        "prompt": text,
    }
    if not tangent.gains(engine(case, spec)):
        return "no adjustable gains", None
    return "eligible", case


def load(models: Path, packet: Path, ref: dict) -> tuple[str, dict | None]:
    """Check the public packet and decision digest, including the selected model."""
    text, rows = release.packet(packet)
    tag = content_hash([text, rows])
    if tag != ref["public"] or len(rows) != ref["forecasts"]:
        raise ValueError("Different training data")
    choice, pool = decision.load(models / tag, ref["decision"])
    if choice["order"] != ref["order"] or choice["public"] != tag:
        raise ValueError("Changed parent selection")
    return intake(pool[choice["order"][0]], text, rows)


def manifest(models: Path) -> dict:
    receipt = sealed_read(models / "manifest.json")
    if (
        receipt["training_only"] is not True
        or not receipt["tasks"]
        or any(Path(n).name != n or n in {"", ".", ".."} for n in receipt["tasks"])
    ):
        raise ValueError("Expected a training-only manifest")
    return receipt


def samples(case: dict) -> tuple[dict, dict, dict]:
    """Anchor scales to simulated training levels. Always freeze them for replay."""
    e = engine(case, case["spec"])
    data = e.model.run(e.records, e.start)
    waves = {}
    slots = {}
    for s in case["drivers"]:
        if s in e.model.states:
            signals = [x[e.model.states.index(s)] for _, x in data]
        elif s in e.model.forcings:
            signals = [v[1][1][e.model.forcings.index(s)] for v in e.records]
        else:
            raise ValueError("Missing source")
        values = np.concatenate(signals)
        center = float(np.median([v[0] for v in signals]))
        scale = float(np.max(abs(values - center)))
        waves[s] = values
        if 1e-10 < scale < 1e12 and abs(center) < 1e12:
            slots[s] = {
                "center": center,
                "scale": scale,
                "text": f"tanh(({s}-({center!r}))/({scale!r}))",
            }
    err = (e.obs[0] - waves[case["target"]]) / e.scale[0]
    ids = np.cumsum([0, *[len(r.time) for r in e.rows]])
    clocks = [np.linspace(0, 1, n) for n in np.diff(ids)]

    def profile(z):
        bins = np.clip(np.digitize(z, [-0.6, -0.2, 0.2, 0.6]), 0, 4)
        return [
            [int(np.sum(bins == j)), float(round(np.mean(err[bins == j]), 5))]
            if (bins == j).any()
            else [0, None]
            for j in range(5)
        ]

    patterns = {
        s: profile((waves[s] - v["center"]) / v["scale"]) for s, v in slots.items()
    }
    summary = {
        "source_bins": patterns,
        "fraction_of_record": profile(np.concatenate(clocks) * 2 - 1),
        "training_residual_rms": float(np.sqrt(np.mean(err**2))),
        "events": len(e.rows),
    }
    return slots, summary, {"gains": tangent.gains(e), "source_count": len(slots)}
