"""Skip constrained fits in the sealed common-initial training readout comparison."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import initial_order_witness as order
from autoformalism.research import readout_discovery as d
from autoformalism.staged_topology import content_hash
from scripts import affine_certificate as cert
from scripts import readout_transfer_screen as archive
from scripts.run_public_cstr_discovery import checkpoint

# Data identities for replay only. The screen uses no parent, channel or task IDs.
PARENTS = "bdec4de852832c60f43d0e0ce1ae6828058830367f80f39674da00b20c448c01"
SCREEN = "37636607ff2af8a26b266931a1284b402bb2ac103f2b418b24e82c397eca01b3"
GUARD = 1e-9
CAP_SLACK = 2e-8  # final independent acceptance check in fit_ordered


def _bound(design, observed, offset, sd, caps, best) -> tuple[str, float]:
    """Return one sufficient reason to omit a lag, or request its full solve."""
    n, width = observed.shape
    used = observed.size
    x, c = design[:used], offset[:used]
    if (
        not all(np.isfinite(v).all() for v in (design, observed, offset, caps))
        or width < 2
        or not n
        or design.ndim != 2
        or not design.shape[1]
        or len(design) < used
        or offset.shape != (len(design),)
        or caps.shape != (n,)
        or np.any(design < 0)
        or np.any(caps < 0)
        or not 0 < sd < np.inf
    ):
        raise ValueError("Invalid inputs for readout bounds")
    # Any accepted event has max standardized error at most sqrt(m * cap)
    # on its m scored samples. Allow roundoff for adding the offset,
    # reordering the residual and rescaling rows before each dual check.
    residual = observed - c.reshape(n, width)
    budget = np.sqrt((width - 1) * (caps + CAP_SLACK))
    scale = np.max(abs(observed[:, 1:]) + abs(c.reshape(n, width)[:, 1:]), axis=1) / sd
    pad = 256 * (1 + x.shape[1]) * np.finfo(float).eps * (1 + scale + budget)
    if not np.isfinite(pad).all() or pad.max() > 1e-4:
        return "solve", 0.0
    # If all columns and the offset are ordered backwards at t=0, gains
    # cannot reverse the pair. Bound t=0 magnitudes from post-initial caps
    # so the solver's relative order tolerance also cannot close the gap.
    initial = x[::width]
    first = c[::width]
    later = x.reshape(n, width, -1)[:, 1:]
    size = later.max(axis=(0, 1))
    if (size > 0).all():
        limit = np.max(abs(residual[:, 1:]) + (budget + pad)[:, None] * sd)
        scale = max(
            1.0,
            abs(observed).max(),
            abs(first).max() + limit * (initial / size).sum(axis=1).max(),
        )
        gap = observed[:, 0, None] - observed[:, 0]
        hi, lo = np.where(gap * 0.5 > GUARD * scale)
        backwards = (first[hi] <= first[lo]) & (initial[hi] <= initial[lo]).all(axis=1)
        if backwards.any():
            return "order", float(gap[hi[backwards], lo[backwards]].max() / 2)
    if best is not None:
        lower = cert.readout_lower(design, observed, offset, sd)
        if lower > (np.sqrt(best) + pad.max()) ** 2 + GUARD:
            return "dominated", float(lower - best)
    # Every accepted fit has event loss <= cap + slack, hence its mean
    # loss divided event by event by those ceilings is at most one.
    w = 1 / np.sqrt(caps + CAP_SLACK)
    gain = np.repeat(w, width)
    lower = cert.readout_lower(
        x * gain[:, None], residual * w[:, None], np.zeros_like(c), sd
    )
    if lower > (1 + np.max(w * pad)) ** 2 + GUARD:
        return "caps", float(lower - 1)
    return "solve", 0.0


def _panel(case, shot, exhaustive: bool = False) -> dict:
    """Visit lags and supports in the original order, keeping one fit per support."""
    (engine, params, extra, caps), ctx, *_ = archive.branch(case, shot)
    ids = [r.trajectory_id for r in engine.rows]
    if any(not k.startswith("train_") for k in ids + [r.trajectory_id for r in extra]):
        raise ValueError("Expected training rows")
    obs = engine.obs[engine.names.index(ctx.target)].reshape(len(ids), -1)
    sd = engine.scales[ctx.target]
    initial = float(np.median([r.targets[ctx.source][0] for r in engine.rows]))
    t = engine.rows[0].time
    if (
        t[1] <= t[0]
        or not np.allclose(np.diff(t), t[1] - t[0])
        or any(
            not np.allclose(np.asarray(row.time) - row.time[0], np.asarray(t) - t[0])
            for row in engine.rows
        )
    ):
        raise ValueError("Inconsistent time grids")
    grid = np.geomspace(2 * (t[1] - t[0]), t[-1] - t[0], 25).tolist()
    records, best = [], {}
    for i, (tau, data) in enumerate(
        d._simulations(engine, ctx, params, extra, grid, initial)
    ):
        if i == 0:
            scales = {
                k: float(np.sqrt(np.mean(data[k][: obs.size] ** 2)))
                for k in ctx.neighbours
                if np.isfinite(data[k]).all()
                and min(data[k]) >= 0
                and np.ptp(data[k][: obs.size]) > 0
            }
            terms = d.menu(tuple(scales))
            scales[d.LAG] = 1.0
        offset = data[ctx.offset]
        for support in terms:
            design = d._columns(data, scales, support)
            key = d._key(support)
            prior = best.get(key, {}).get("nmse")
            reason, margin = (
                ("solve", 0.0)
                if exhaustive
                else _bound(design, obs, offset, sd, caps, prior)
            )
            row = {
                "key": key,
                "tau": tau,
                "action": reason,
                "margin": margin,
                "prior": prior,
            }
            records.append(row)
            if reason != "solve":
                continue
            try:
                gains = order.fit_ordered(design, obs, offset, sd, caps)
            except (ArithmeticError, np.linalg.LinAlgError):
                row["result"] = "unresolved"
                continue
            if np.min(gains[1:]) <= 1e-10 * sd:
                row["result"] = "inactive"
                continue
            y = (obs.ravel() - offset[: obs.size]).reshape(obs.shape)
            residual = (design[: obs.size] @ gains).reshape(obs.shape) - y
            loss = np.mean((residual[:, 1:] / sd) ** 2, axis=1)
            score = float(loss.mean())
            row.update(result="eligible", nmse=score)
            if prior is None or score < prior:
                best[key] = {
                    "terms": [list(t) for t in support],
                    "tau": tau,
                    "gains": gains.tolist(),
                    "nmse": score,
                    "per_event": loss.tolist(),
                }
    return {
        "ids": ids,
        "initial": initial,
        "grid": grid,
        "scales": scales,
        "caps": caps.tolist(),
        "n_supports": len(terms),
        "ordered": best,
        "profiles": records,
    }


def _verify(result: dict, expected: dict) -> dict:
    """Compare all eligible sets, selected lags, gains and event scores."""
    screen = expected["screen"]
    keys = ("ids", "initial", "grid", "n_supports")
    if any(result[k] != screen[k] for k in keys) or (
        result["ordered"].keys() != screen["ordered"].keys()
        or result["scales"].keys() != screen["scales"].keys()
    ):
        raise ValueError("Different design or set of eligible supports")

    def agree(a, b):
        return np.allclose(a, b, rtol=1e-9, atol=1e-12)

    if not agree(result["caps"], [r["cap"] for r in expected["diagnosis"]["events"]]):
        raise ValueError("Changed event caps")
    if any(not agree(v, screen["scales"][k]) for k, v in result["scales"].items()):
        raise ValueError("Changed basis scales")
    for key, ref in screen["ordered"].items():
        trial = result["ordered"][key]
        if (
            ref["tau"] != trial["tau"]
            or ref["terms"] != trial["terms"]
            or any(not agree(ref[k], trial[k]) for k in ("nmse", "gains", "per_event"))
        ):
            raise ValueError(f"Different support winner for {key}")
    records = result["profiles"]
    if len(records) != screen["n_supports"] * len(screen["grid"]):
        raise ValueError("Incomplete profile roster")
    return {
        "attempts": len(records),
        "matched": len(screen["ordered"]),
        "actions": dict(Counter(r["action"] for r in records)),
        "outcomes": dict(Counter(r["result"] for r in records if "result" in r)),
    }


def _job(job):
    root, label, key, case, shot, exhaustive = job
    return checkpoint(
        root / "panels",
        label,
        content_hash([key, label]),
        partial(_panel, case, shot, exhaustive),
    )


def _code() -> dict:
    return archive.identity() | {
        p.name: content_hash(p.read_text())
        for p in (
            Path(__file__),
            Path(cert.__file__),
            Path(checkpoint.__code__.co_filename),
        )
    }


def run(root: Path, workers: int = 2, *, exhaustive: bool = False) -> dict:
    """Compare archived data only after independently fitting each panel."""
    if not 1 <= workers <= 4:
        raise ValueError("Choose one to four workers")
    raw = archive.upstream.inputs()
    parent = sealed_read(archive.upstream.ROOT / "summary.json")
    old = sealed_read(archive.upstream.ROOT / "plan.json")
    cases = {name: case for name, (case, _) in raw.items()}
    shots = parent["results"]
    archive_plan = sealed_read(archive.ROOT / "plan.json")
    if (
        parent["artifact_sha256"] != PARENTS
        or parent["plan"] != old["artifact_sha256"]
        or content_hash(raw) != old["cases"]
        or content_hash([cases, shots]) != archive_plan["source"]
    ):
        raise ValueError("Changed archived parent data")
    code = _code()
    drift = sorted(k for k, v in archive_plan["code"].items() if code.get(k) != v)
    plan = sealed_write(
        root / "plan.json",
        {
            "parents": PARENTS,
            "comparison": SCREEN,
            "code": code,
            "runtime": _runtime(),
            "archived_code_differences": drift,
            "training_only": True,
            "exhaustive": exhaustive,
        },
    )
    key = plan["artifact_sha256"]
    jobs = [
        (root, f"{name}-{start}-common", key, case, shots[name][start], exhaustive)
        for name, case in cases.items()
        for start in archive.f.STARTS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(zip([j[1] for j in jobs], pool.map(_job, jobs), strict=True))
    reference = sealed_read(archive.ROOT / "screen.json")
    if (
        reference["artifact_sha256"] != SCREEN
        or reference["plan"] != archive_plan["artifact_sha256"]
        or code != _code()
    ):
        raise ValueError("Changed comparison or implementation")
    stats, winners = {}, {}
    for label, result in results.items():
        expected = sealed_read(archive.ROOT / "screens" / f"{label}.json")
        if (
            expected["upstream"] != content_hash([reference["plan"], label])
            or content_hash(expected["result"]) != reference["results"][label]
        ):
            raise ValueError("Changed historical profile")
        stats[label] = _verify(result, expected["result"])
    for name in cases:
        tables = [results[f"{name}-{s}-common"]["ordered"] for s in archive.f.STARTS]
        win = d.choose(tables)
        ref = reference["parents"][name]
        if not win or win != ref["common"]["key"]:
            raise ValueError("Changed paired selection")
        winners[name] = {
            "key": win,
            "scores": [t[win]["nmse"] for t in tables],
            "upstream_issues": ref["upstream"]["issues"],
        }
    totals = Counter()
    for panel in stats.values():
        totals.update(panel["actions"])
        totals.update(attempts=panel["attempts"], matched=panel["matched"])
    return sealed_write(
        root / "results.json",
        {"plan": key, "panels": stats, "winners": winners, "totals": dict(totals)},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--exhaustive", action="store_true")
    args = cli.parse_args()
    with _lock(args.root):
        print(run(**vars(args))["artifact_sha256"])
