"""What can separate error averages tell us about a joint equation edit?

Hold the fitted parent and inputs fixed. Only post-start residuals are
varied in the mathematical check. No data files or requests are changed.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.fit_recovery_search import _tangent
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import parents, positive, prepare, review, run, search, tangent


def basis(a: np.ndarray) -> np.ndarray:
    """Orthonormal basis for the linear summaries, allowing redundancy."""
    lengths = np.linalg.norm(a, axis=0)
    scaled = a[:, lengths > 0] / lengths[lengths > 0]
    u, d, _ = np.linalg.svd(scaled, full_matrices=False)
    return u[:, d > 1e-10]


def component(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    return q @ (q.T @ r)


def envelope(r: np.ndarray, q: np.ndarray, d: np.ndarray) -> tuple:
    """Sharp endpoints for each squared score given Q' r and ||r||."""
    if len(r) - q.shape[1] < 2:
        raise ValueError("At least two unconstrained residual coordinates required")
    known = component(q, r)
    hidden = d - component(q, d)
    radius = np.linalg.norm(r - known)
    center = d.T @ known
    gap = radius * np.linalg.norm(hidden, axis=0)
    return np.maximum(0, abs(center) - gap) ** 2, (abs(center) + gap) ** 2


def alternatives(
    r: np.ndarray, q: np.ndarray, d: np.ndarray, others: np.ndarray
) -> Iterator[tuple[str, np.ndarray]]:
    """First try reflection. Next attain other families' largest possible scores."""
    known = component(q, r)
    yield "reflect", 2 * known - r
    radius = np.linalg.norm(r - known)
    _, high = envelope(r, q, d)
    for j in np.argsort(-high, kind="stable"):
        if not others[j]:
            continue
        u = d[:, j] - component(q, d[:, j])
        if np.linalg.norm(u) <= 1e-12:
            continue
        step = u * (radius / np.linalg.norm(u))
        yield "rotate", known + (step if d[:, j] @ known >= 0 else -step)


def _layout(e, box: dict) -> tuple:
    """Reproduce every error bin, keeping initial observations fixed."""
    sim = e.model.run(e.records, e.start)
    pred = np.concatenate([out[0] for out, _ in sim])
    times = [np.linspace(0, 1, len(x.time)) for x in e.rows]
    post = np.concatenate(times) > 0
    levels = []
    for k, slot in box["slots"].items():
        if k in e.model.states:
            x = np.concatenate([z[e.model.states.index(k)] for _, z in sim])
        else:
            x = np.concatenate(
                [rec[1][1][e.model.forcings.index(k)] for rec in e.records]
            )
        levels.append((x - slot["center"]) / slot["scale"])
    levels.append(np.concatenate(times) * 2 - 1)
    ids = np.digitize(np.column_stack(levels), [-0.6, -0.2, 0.2, 0.6])
    bins = np.eye(5)[ids].reshape(len(pred), -1)
    r = (e.obs[0] - pred) / e.scale[0]
    if not _same(box, bins, r):
        raise ValueError("Parent no longer produces the saved error summary")
    weights = np.concatenate(
        [np.full(len(t) - 1, 1 / np.sqrt(len(times) * (len(t) - 1))) for t in times]
    )
    return pred, r, bins, post, weights


def _same(box: dict, bins: np.ndarray, residual: np.ndarray) -> bool:
    p = box["patterns"]
    profiles = [p["source_bins"][k] for k in box["slots"]]
    profiles.append(p["fraction_of_record"])
    computed = []
    for group in bins.T:
        errors = residual[group > 0]
        computed.append(
            [len(errors), round(float(errors.mean()), 5) if len(errors) else None]
        )
    return computed == [
        pair for profile in profiles for pair in profile
    ] and np.isclose(
        np.sqrt(np.mean(residual**2)),
        p["training_residual_rms"],
        atol=1e-12,
        rtol=1e-12,
    )


def _directions(e, post: np.ndarray, w: np.ndarray, terms: list[str]) -> tuple:
    """Recover the existing first-visit score as (d' r)^2 for standardized r."""
    active = [k for k, on in zip(e.keys, e.free, strict=True) if on]
    cols = [active.index(k) for k in tangent.gains(e)]
    jac = _tangent(e)(e.start)[0][post]
    wj = w[:, None] * jac / e.scale[0]
    projection = basis(wj[:, cols])
    stages = tangent.stages(e, sorted(e.graph["sources"][e.names[0]]))
    directions = []
    for i in range(0, len(terms), 32):
        z = w[:, None] * stages.columns(terms[i : i + 32]) / e.scale[0]
        v = z - component(projection, z)
        lengths = np.linalg.norm(v, axis=0)
        ok = lengths > 1e-9 * np.linalg.norm(z, axis=0)
        directions.append(
            np.divide(w[:, None] * v, lengths, out=np.zeros_like(v), where=ok)
        )
    return np.column_stack(directions), w[:, None] * wj


def _best(scores: np.ndarray, families: np.ndarray) -> dict:
    """Credit the algorithm for making the best binding within a nominated family."""
    i = int(np.argmax(scores))
    return {"family": str(families[i]), "reduction": float(scores[i])}


def _recover(
    r: np.ndarray, d: np.ndarray, summaries: np.ndarray, families: np.ndarray
) -> dict:
    q = basis(summaries)
    actual = (r @ d) ** 2
    fitted = _best((component(q, r) @ d) ** 2, families)
    same = families == fitted["family"]
    return {
        "rank": q.shape[1],
        "family": fitted["family"],
        "fraction": float(actual[same].max() / actual.max()),
    }


def diagnose(box: dict, choice: dict | None) -> dict:
    """Construct a checkable counterexample or leave the ranking unresolved."""
    case = box["case"]
    e = parents.engine(case, case["spec"])
    pred, full, bins, post, w = _layout(e, box)
    pool = search.menu(box["slots"], search.families("wide", 0))
    terms = sorted(pool, key=lambda k: (len(k), k))
    families = np.array([pool[t]["family"] for t in terms])
    d, gradients = _directions(e, post, w, terms)
    r, b = full[post], bins[post]
    actual = (r @ d) ** 2
    best = _best(actual, families)
    if choice is None:
        if actual.max() > max(1e-16, np.linalg.norm(w * r) ** 2 * 1e-10):
            raise ValueError("Missing archived choice")
        return {"fit": None, "reason": "No appreciable local gain"}
    if not np.isclose(
        best["reduction"], choice["local_reduction"], atol=1e-14, rtol=1e-8
    ):
        raise ValueError("Mismatch with the archived full-trajectory ranking")
    original = choice["family"]
    own = families == original
    winning = terms.index(choice["expression"])
    if families[winning] != original or not np.isclose(
        actual[winning], actual.max(), atol=1e-14, rtol=1e-8
    ):
        raise ValueError("Different winning binding")
    # Even the mean, variance and parent loss gradients are given to the observer.
    constraints = np.column_stack([b, pred[post], gradients, w**2])
    q = basis(constraints)
    low, high = envelope(r, q, d)
    witness = None
    for kind, other in alternatives(r, q, d, ~own):
        scores = (other @ d) ** 2
        if scores.max() <= scores[own].max() * (1 + 1e-6) + 1e-14:
            continue
        alt = full.copy()
        alt[post] = other
        response = pred + e.scale[0] * alt
        domain = case["contract"]["target_domains"][case["target"]]
        if (domain == "positive" and response.min() <= 0) or (
            domain == "nonnegative" and response.min() < 0
        ):
            continue
        if not _same(box, bins, alt):
            continue
        if not (
            np.isclose(np.std(response), np.std(e.obs[0]), atol=1e-10, rtol=1e-10)
            and np.allclose(q.T @ other, q.T @ r, atol=1e-9, rtol=1e-9)
        ):
            raise ValueError("Inconsistent alternative")
        j = int(np.argmax(scores))
        if actual[families == families[j]].max() >= actual.max() * (1 - 1e-6):
            continue
        search.append(e.spec, case["target"], terms[j])
        witness = {
            "construction": kind,
            "other": _best(scores, families),
            "original_family_reduction": float(scores[own].max()),
            "observed_other_reduction": float(actual[families == families[j]].max()),
            "binding": pool[terms[j]],
            "max_bin_sum_change": float(np.max(abs(b.T @ (other - r)))),
        }
        break
    probes = d[:, np.isin(families, search.SEED)]
    cubic = d[:, np.isin(families, [*search.SEED, "X**2*Y"])]
    return {
        "panel": review.panel(case["rows"]),
        "observations": len(r),
        "fit": {"family": original, "reduction": float(actual.max())},
        "witness": witness,
        "residual_dimensions": len(r) - q.shape[1],
        "binding_envelope": [float(low[winning]), float(high[winning])],
        "estimates": {
            k: _recover(r, d, x, families)
            for k, x in (
                ("bins", b),
                ("probes", probes),
                ("both", np.column_stack([b, probes])),
                ("through_cubic", np.column_stack([b, cubic])),
            )
        },
    }


def _identity() -> dict:
    return {
        "engine": run.identity(),
        "driver": content_hash(Path(__file__).read_text()),
        "panel": content_hash(Path(review.__file__).read_text()),
        "synthetic": content_hash(Path(positive.__file__).read_text()),
    }


def study(source: Path, root: Path) -> dict:
    """Use only saved training inputs and first-visit fixed-library controls."""
    index = prepare.check(source)
    source_files = {
        row["label"]: (
            row,
            sealed_read(source / "controls" / row["label"] / "wide" / "rank-0.json"),
        )
        for row in index["tasks"].values()
        if "label" in row
    }
    synthetic = {
        name: sealed_read(source / "known" / name / "wide" / "rank-0.json")
        for name in positive.TRUTHS
    }
    code = _identity()
    with _lock(root):
        config = {k: item["artifact_sha256"] for k, (_, item) in source_files.items()}
        pin = locks.pin(
            root,
            {
                "inputs": config,
                "index": index["artifact_sha256"],
                "controls": {k: v["artifact_sha256"] for k, v in synthetic.items()},
            },
            code,
        )
        result = {}
        for tag, (row, item) in source_files.items():
            box = prepare.snapshot(source, row)
            work = partial(diagnose, box, item["value"]["chosen"])
            out = locks.stage(root, tag, content_hash([pin, tag]), work)
            result[tag] = out
            print(
                tag,
                (out["fit"] or {}).get("family"),
                (out.get("witness") or {}).get("construction"),
                flush=True,
            )
        controls = {}
        for name, item in synthetic.items():
            work = partial(diagnose, positive.make(name), item["value"]["chosen"])
            controls[name] = locks.stage(
                root, "sim-" + name, content_hash([pin, name]), work
            )
        if code != _identity():
            raise ValueError("Code changed during analysis")
        return sealed_write(
            root / "summary.json", {"plan": pin, "tasks": result, "controls": controls}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    print(study(**vars(cli.parse_args()))["artifact_sha256"])
