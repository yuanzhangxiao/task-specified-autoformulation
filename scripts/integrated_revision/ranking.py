"""Spend the same slots where a simulated rate can transmit new information.

Local linearization and leaving whole design blocks out of a ridge projection
are ranking heuristics only. The frozen parent saw all of these experiments.
No measurement after initialization serves as an ODE driver.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict

import numpy as np

from scripts.feedback_paths import integrate
from scripts.function_revision import geometry, optimize
from scripts.graph_release import locks
from scripts.robust_transfer import models
from scripts.robust_transfer.surgery import Seed
from scripts.shape_screen.choice import RIDGE, Panel

from . import edits, ports
from .waveforms import Responses


def design(proposal, coords, delta, reset):
    """Two endpoint values of the linearized readout per interval."""
    if proposal.relay:
        axis = coords[proposal.port.carrier]
        forcing = axis ** len(proposal.relay[0].factors)
        if proposal.center is not None:
            forcing = forcing - 2 * proposal.center * axis
        name = proposal.relay[0].effects[0][1:]
        coords = coords | {
            name: edits.filter_axis(
                forcing, delta, reset, proposal.rate, proposal.start
            )
        }
    columns = []
    for v in proposal.readouts:
        a, *others = v.factors
        col = integrate.shape(v.shape, coords[a], proposal.width, np)
        for b in others:
            col = col * coords[b]
        columns.append(col)
    return np.column_stack(columns)


def unstack(trace, mesh, x):
    """Undo the equal-design weights before contrasting comparable events."""
    n, ny = trace.weights.shape
    raw = x.reshape(n, ny, -1)[np.argsort(trace.order)] / trace.weights[:, :, None]
    return raw.transpose(1, 0, 2) * mesh.weight[:, None, None]


def reductions(response, obs, dx):
    """Measure a phase-sensitive signed fit and transfer between contrast pairs."""
    y = response.apply(obs)
    x = response.apply(dx)
    energy = float(y @ y)
    norm = np.linalg.norm(x, axis=0)
    # A common-mode response may cancel exactly across the paired inputs.
    use = norm > 1e-11 * np.maximum(np.linalg.norm(dx, axis=(0, 1)), 1e-30)
    if not np.any(use) or energy <= 0:
        return None
    x = x[:, use] / norm[use]
    gain = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ y)
    r = y - x @ gain
    fit = 1.0 - float(r @ r) / energy
    parts = response.grouped(np.column_stack((y, x)))
    if len(parts) < 3:
        return fit, None
    blocks = np.vstack(parts)
    p = Panel(blocks[:, 0], tuple(map(len, parts)), np.empty((len(blocks), 0)))
    return fit, 1.0 - float(p.scores(blocks[:, 1:]).sum()) / energy


def _nuisance(trace, seed, drop):
    """Local residual after removing the departing gains and their widths."""
    p = trace.panel
    if not drop:
        return p
    adjust = p.refit[:, drop] @ np.asarray(seed.theta)[list(drop)]
    widths = [trace.field.widths[k] for k in drop if k in trace.field.widths]
    return Panel(
        p.residual + adjust, p.sizes, np.delete(p.refit, [*drop, *widths], axis=1)
    )


def _score(trace, seed, reference, response, proposal, drop, x):
    observed = response.ev.t.data
    dx = unstack(trace, observed.mesh, x)
    score = reductions(response, observed.reference * observed.mesh.weight[:, None], dx)
    if score is None:
        return None
    in_sample, cross = score
    losses = _nuisance(trace, seed, drop).scores(x)
    level = 1.0 - float(losses.sum()) / max(float(reference.sum()), 1e-12)
    # Clip outlying transfer costs. One ill-conditioned tangent should
    # influence the rank without entirely deciding the nonlinear search.
    value = (
        0.4 * in_sample
        + 0.3 * np.clip(0 if cross is None else cross, -1, 1)
        + 0.3 * np.clip(level, -1, 1)
    )
    return {
        "gain": float(value),
        "contrast": in_sample,
        "contrast_transfer": cross,
        "level_transfer": level,
        "wins": int((losses < reference).sum()),
        "n_designs": len(losses),
    }


def _diversify(rows, number):
    """First cover distinct deficits, then diversify delays and rate locations."""
    seen = set()
    chosen = []
    remaining = list(rows)
    while remaining and len(chosen) < number:

        def key(item):
            p = item["port"]
            q = (p["source"], p["target"])
            return (
                q in seen,
                ("timing", item["timing"]) in seen,
                ("site", p["carrier"], p["receiver"]) in seen,
            )

        # The list was already sorted by score and cost. Do not favor
        # diversity over all useful directions when a new channel is weak.
        useful = [
            v
            for v in remaining
            if v["gain"] > 0 and v["gain"] >= remaining[0]["gain"] * 0.4
        ]
        j = min(useful or remaining, key=key)
        p = j["port"]
        seen.update(
            (
                (p["source"], p["target"]),
                ("timing", j["timing"]),
                ("site", p["carrier"], p["receiver"]),
            )
        )
        chosen.append(j)
        remaining = [v for v in remaining if v["graph"] != j["graph"]]
    return chosen


def choose(problem, ev, parent, number=3, skip=()):
    """Expose the full set of locations, ranking, ties and actual initial vectors."""
    if not 0 <= number <= 3:
        raise ValueError("Illegal opportunity count")
    invite = ports.eligible(problem, ev, parent)
    result = {
        "action": invite["action"],
        "seeds": [],
        "ranked": [],
        "declined": {},
        "trace_calls": 0,
    }
    if not number or invite["action"] != "offer":
        return result
    seed = Seed.parent(parent)
    t = ev.t
    f = models.build(t.brief, seed.model, seed.addition)
    m = f.model
    locations = ports.opportunities(ev, m)
    result["ports"] = [asdict(q) for q in locations]
    if not locations:
        return result | {"action": "no_legal_source"}
    response = Responses(ev, ev.missing(m.edges))
    result["trace_calls"] = 1
    try:
        trace = geometry.trace(f, t.data, np.asarray(seed.theta))
        reference = trace.panel.scores(np.empty((len(trace.panel.residual), 0)))
    except optimize.FAILURES as exc:
        return result | {"action": "unresolved_" + type(exc).__name__}
    n = len(m.flows)
    strengths = np.linalg.norm(trace.panel.refit[:, :n], axis=0) * abs(
        np.array(seed.theta[:n])
    )
    drops = sorted(range(n), key=lambda i: (strengths[i], m.flows[i].canonical({})))
    failed = Counter()
    entries = defaultdict(list)
    speeds = edits.rates(t.data)
    for q in locations:
        if not trace.axis(q.carrier):
            failed["constant_carrier"] += 1
            continue
        for proposal in edits.generate(q, m, trace.coords, speeds):
            child, drop, why = edits.eligible(
                problem, ev, m, proposal, drops, seed.addition
            )
            if why:
                failed[why] += 1
                continue
            values = design(
                proposal, trace.coords, t.data.mesh.batch.delta, trace.reset
            )
            entries[q.receiver].append((child, proposal, drop, values))
    candidates = []
    offers = {}
    for label, options in entries.items():
        try:
            matrix = trace.project(label, np.column_stack([x[-1] for x in options]))
        except optimize.FAILURES as exc:
            failed["projection_" + type(exc).__name__] += len(options)
            continue
        j = 0
        for child, proposal, drop, values in options:
            x = matrix[:, j : j + values.shape[1]]
            j += values.shape[1]
            try:
                score = _score(trace, seed, reference, response, proposal, drop, x)
                if score is None:
                    failed["no_contrast_tangent"] += 1
                    continue
                init = edits.transport(t, seed, proposal, drop)
            except optimize.FAILURES as exc:
                failed["unusable_" + type(exc).__name__] += 1
                continue
            key = init.identity()
            if key in skip or key in offers:
                failed["duplicate_start"] += 1
                continue
            offers[key] = init
            candidates.append(
                score
                | {
                    "port": asdict(proposal.port),
                    "mode": proposal.mode,
                    "timing": proposal.timing,
                    "rate": proposal.rate,
                    "removal": list(drop),
                    "cost": list(child.cost),
                    "seed": key,
                    "graph": child.key,
                }
            )
    candidates.sort(
        key=lambda r: (
            -round(r["gain"], 10),
            r["cost"],
            r["mode"],
            r["rate"],
            r["seed"],
        )
    )
    chosen = _diversify(candidates, number)
    result.update(
        seeds=[asdict(offers[v["seed"]]) for v in chosen],
        selected=[x["seed"] for x in chosen],
        ranked=candidates,
        ties=[
            sum(abs(v["gain"] - w["gain"]) <= 1e-10 for v in candidates) for w in chosen
        ],
        declined=dict(sorted(failed.items())),
        n_designs=len(reference),
    )
    if not chosen:
        result["action"] = "no_qualified_direction"
    return locks.plain(result)
