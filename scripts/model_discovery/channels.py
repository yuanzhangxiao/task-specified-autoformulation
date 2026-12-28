"""Align a separate sensor panel to fixed training events after model selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import content_sha256
from scripts.feedback_paths import integrate, public
from scripts.flow_verifier import language
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import measurement, training
from scripts.process_evidence import coordinates

from . import calibrate, inputs


@dataclass(frozen=True)
class Panel:
    brief: public.Brief
    events: calibrate.Events
    observations: dict[str, np.ndarray]
    reference: dict[str, np.ndarray]
    matches: dict[str, list[dict]]
    identity: dict


def trace(t: training.Training, trial: dict, parts: int) -> dict[str, np.ndarray]:
    """Fitted starts and model rollouts, never later observations. Include t=0."""
    from scripts.feedback_paths import graph

    b, d = t.brief, t.data
    p = np.array(trial["result"]["theta"], dtype=float)
    batch = d.mesh.batch
    if trial["result"]["issues"] or parts <= 0:
        raise ValueError("Need a qualified fit and a positive resolution")
    if "model" in trial["option"]:
        m = graph.restore(b, trial["option"]["model"])
        f = integrate.Field.build(b, m)
        x, dense = integrate.Integrator(f, d.mesh, parts).run(p)
        if integrate.domain_errors(f, d.mesh, dense, p):
            raise ArithmeticError("Hidden rollout failed domain checks")
        post = f.values(x, p)[len(b.y) :]
        initial = f.starts(p)[len(b.y) :]
        keys = m.z
    else:
        spec = coordinates.Link.restore(b, trial["option"]["readout"])
        _, dense = coordinates.Solver(b, spec, d.mesh, parts).run(p)
        post = dense[1:, parts - 1 :: parts]
        initial, keys = np.zeros(1), ("z1",)
    if post.shape != (len(keys), sum(batch.sizes)) or not np.isfinite(post).all():
        raise ArithmeticError("Incomplete hidden trace")
    return {
        k: np.concatenate(
            [
                np.r_[initial[i], v]
                for v in np.split(post[i], np.cumsum(batch.sizes)[:-1])
            ]
        )
        for i, k in enumerate(keys)
    }


def schedule_key(request: dict) -> str:
    """Identify groups by numerical schedules, independent of JSON representation."""

    def canonical(x):
        if isinstance(x, dict):
            return {k: canonical(v) for k, v in x.items()}
        if isinstance(x, list):
            return [canonical(v) for v in x]
        if type(x) not in (int, float) or not np.isfinite(float(x)):
            raise ValueError("Non-numeric schedule")
        return float(x) if x else 0.0

    return ids.content_hash(canonical(request))


def channels(t: training.Training, rich: public.Brief, rows: list[dict]) -> tuple:
    """Require the same clocks, preparation, commands and shared observations."""
    b = t.brief
    a = {c.name: c for c in b.task.channels}
    other = {c.name: c for c in rich.task.channels}
    if (
        b.task.initialization != rich.task.initialization
        or b.task.interpolation != rich.task.interpolation
        or set(other) - a.keys() != set(rich.task.names("targets")) - a.keys()
        or any(other.get(k) != v for k, v in a.items())
    ):
        raise ValueError("Incompatible measurement or preparation contract")
    new = sorted(set(other) - a.keys())
    by_id = {r["trajectory_id"]: r for r in rows}
    if (
        not new
        or len(by_id) != len(rows)
        or len(t.rows) != len(rows)
        or set(by_id) != {r["trajectory_id"] for r in t.rows}
    ):
        raise ValueError(
            "Expected the same distinct events and additional observations"
        )
    groups = []
    values = {k: [] for k in new}
    ref = {k: [] for k in b.keys}
    for r in t.rows:
        observed = by_id[r["trajectory_id"]]
        common = {k: v for k, v in observed.items() if k != "targets"}
        if common != {k: v for k, v in r.items() if k != "targets"}:
            raise ValueError("Event identifiers, clocks or forcing differ")
        if set(observed["targets"]) != set(r["targets"]) | set(new) or any(
            observed["targets"][k] != v for k, v in r["targets"].items()
        ):
            raise ValueError("Shared target measurements differ")
        for k in new:
            v = observed["targets"][k]
            if len(v) != len(r["time"]) or any(
                type(x) not in (int, float) or not np.isfinite(x) for x in v
            ):
                raise ValueError("Need complete finite sensor observations")
            domain = other[k].domain
            if (domain == "positive" and min(v) <= 0) or (
                domain == "nonnegative" and min(v) < 0
            ):
                raise ValueError("Sensor outside declared domain")
            values[k].extend(v)
        # Grouping uses only the schedules and the original task's measured starts.
        request = integrate.inputs(r)
        groups.append(schedule_key(request))
        signals = r["inputs"] | r["auxiliaries"] | r["covariates"] | r["targets"]
        for k, name in b.keys.items():
            v = signals[name]
            ref[k].extend(v if isinstance(v, list) else [v] * len(r["time"]))
    design = calibrate.Events.build([len(r["time"]) for r in t.rows], groups)
    return (
        design,
        {k: np.array(v, float) for k, v in values.items()},
        {k: np.array(v, float) for k, v in ref.items()},
    )


def match(b: public.Brief, rich: public.Brief, old: dict, extra: dict, names) -> dict:
    """Bind an implicit actor only by an unambiguous, independently named role."""
    language.compile_program(b, old)
    language.compile_program(rich, extra)
    links = {k: [] for k in names}

    def key(brief, claim):
        return (
            claim["kind"],
            claim["role"],
            brief.keys[claim["source"]],
            brief.keys[claim["target"]],
        )

    for citation, src in old.items():
        for q in src["claims"]:
            if q["actor"] != "internal" or q["role"] != "required":
                continue
            wanted = key(b, q)
            candidates = [
                (k, v)
                for k, line in extra.items()
                if line["quote"] == src["quote"]
                for v in line["claims"]
                if key(rich, v) == wanted
            ]
            if len(candidates) != 1:
                continue
            line, claim = candidates[0]
            name = rich.keys.get(claim["actor"])
            if name in links:
                links[name].append(
                    {"citation": citation, "claim": q, "measured_citation": line}
                )
    return links


def load(t: training.Training, reading: dict, packet, extra: dict) -> Panel:
    """Read the additional public training view independently of the constructor."""
    before = inputs.files(packet)
    prompt = (packet / "proposer_prompt.txt").read_text()
    task, law, split = [
        read_seal(packet / f"{n}.json") for n in ("task", "observation", "train")
    ]
    if (
        packet.name != "packet_" + content_sha256([prompt, task, law, split])[:16]
        or split["name"] != "train"
        or split.get("representation") is not None
        or split["fingerprint"] != content_sha256(split["rows"])
        or law["post_start_errors"] != "none"
        or t.noisy
        or not t.measured.all()
    ):
        raise ValueError("Need matching dense clean training views")
    b = public.Brief(prompt, training.Task.model_validate(task))
    for name in b.task.names("targets"):
        measurement.noise(law, name)
    rows = [
        {k: v for k, v in r.items() if k not in ("fixed_covariates", "external_inputs")}
        | {"inputs": r["external_inputs"], "covariates": r["fixed_covariates"]}
        for r in split["rows"]
    ]
    events, values, ref = channels(t, b, rows)
    links = match(t.brief, b, reading, extra, values)
    if inputs.files(packet) != before:
        raise ValueError("Changed extra sensor evidence")
    return Panel(
        b,
        events,
        values,
        ref,
        links,
        {"files": before, "reading": ids.content_hash(extra)},
    )
