"""Issue input-only forecasts after fitting. Audit every forecast independently."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.orion_feedback import data
from scripts.orion_grouped import cold

from . import edits, flow, train


def identity() -> dict:
    """Pin both numerical integration paths and all training dependencies."""
    return {
        "train": train.identity(),
        "audit": content_hash(Path(replay.__file__).read_text()),
        "prediction": content_hash(Path(__file__).read_text()),
    }


def unpack(graph: dict) -> tuple[tuple[str, ...], np.ndarray]:
    """Read a fixed grammar. Never evaluate equation strings or import callables."""
    keys = (
        "input",
        "target",
        "orientation",
        "terms",
        "equations",
        "parameters",
        "scales",
    )
    if set(graph) != set(keys) or not isinstance(graph["terms"], list):
        raise ValueError("Unrecognized model")
    terms = tuple(graph["terms"])
    names = edits.names(terms)
    params = graph["parameters"]
    s = graph["scales"]
    if (
        graph["equations"] != edits.describe(terms)
        or set(names) != set(params)
        or set(s) != {"input", "output", "time", "input_origin", "output_origin"}
        or len(graph["orientation"]) != 2
        or any(type(x) is not int or x not in (-1, 1) for x in graph["orientation"])
        or any(
            type(x) not in (int, float) or not math.isfinite(x)
            for x in (*params.values(), *s.values())
        )
        or min(s[k] for k in ("time", "input", "output")) <= 0
    ):
        raise ValueError("Inconsistent parameters, equations or orientation")
    p = np.array([params[k] for k in names], dtype=float)
    lo, hi = edits.bounds(terms)
    if np.any((p < lo) | (p > hi)):
        raise ValueError("Outside model domain")
    return terms, p


def integrate(
    e: data.Event, terms: tuple[str, ...], p: np.ndarray
) -> tuple[np.ndarray, float]:
    """Primary DOP853 output, max deviation from training's fourfold RK4 mesh."""
    point = p.tolist()
    z = replay.piecewise(
        e.t,
        e.u,
        [0.0, p[10], p[11], e.y[0]],
        lambda v, u: edits.field(v.tolist(), float(u[0]), point, terms),
    )
    if np.any(abs(z[:, :3]) > np.array([1 / p[9], 1, 1]) + 1e-6):
        raise ArithmeticError("Latent domain violation")
    y = z[:, -1]
    comparison = flow.Flow(flow.Inputs([e], 4), terms, jac=False).evaluate(p)[:, -1]
    return y, float(np.max(abs(y[1:] - comparison)))


def forecast(graph: dict, request: dict) -> dict:
    """A future observation or a missing role invalidates the request."""
    terms, p = unpack(graph)
    raw = data.event(request, graph["input"], graph["target"], training=False)
    s = graph["scales"]
    a, b = graph["orientation"]
    e = data.normalize(s, raw)
    try:
        y, gap = integrate(data.Event(e.t, a * e.u, b * e.y), terms, p)
    except (ValueError, ArithmeticError) as err:
        return {"failure": str(err)}
    output = b * y * s["output"] + s["output_origin"]
    output[0] = raw.y[0]
    if not np.isfinite(output).all() or not math.isfinite(gap):
        return {"failure": "Nonfinite forecast"}
    return {"predicted": output.tolist(), "gap": gap, "review": gap > 1e-3}


def requests(config: dict, rows: list[dict], extra: list | None) -> dict:
    """Build requests for omissions, complete training or external schedules."""
    all_rows = {e["trajectory_id"]: inputs(e) for e in rows}
    if extra is not None:
        if (
            config["assign"] != {"full": []}
            or not isinstance(extra, list)
            or not extra
            or any(not isinstance(e, dict) or set(e) != data.REQUEST for e in extra)
        ):
            raise ValueError("External requests require a complete fit and inputs only")
        return {"full": {f"request-{i}": v for i, v in enumerate(extra)}}
    return {
        k: {i: all_rows[i] for i in (omit or sorted(all_rows))}
        for k, omit in config["assign"].items()
    }


def run_one(folder: Path, key: str, graph: dict, request: dict) -> str:
    tag = content_hash([key, graph, request])
    locks.stage(folder, "curve", tag, lambda: forecast(graph, request))
    return sealed_read(folder / "curve.json")["artifact_sha256"]


def _setup(parent, packet, external):
    text, rows = release.packet(packet)
    tr, conf, models = train.locked(parent, text, rows)
    all_requests = requests(conf, rows, external)
    mode = conf["mode"] if external is None else "external"
    config = {
        "fitting": tr["artifact_sha256"],
        "mode": mode,
        "requests": content_hash(all_requests),
    }
    return config, models, all_requests


def _tasks(root, pin, md, req):
    return {
        (part, k, arm): (root / part / content_hash(k) / arm, pin, graph, request)
        for part, requests_i in req.items()
        for k, request in requests_i.items()
        for arm, graph in md[part].items()
    }


def _materialize(config, tasks, pin, digests=None) -> dict:
    curves = {}
    for i, (folder, _, graph, request) in tasks.items():
        part, k, arm = i
        result = sealed_read(folder / "curve.json")
        if result["plan"] != content_hash([pin, graph, request]) or (
            digests is not None and result["artifact_sha256"] != digests[i]
        ):
            raise ValueError("Unexpected forecast receipt")
        curves.setdefault(part, {}).setdefault(k, {})[arm] = result["value"]
    return {"plan": pin, **config, "curves": curves}


def issue(
    root: Path, parent: Path, packet: Path, workers: int, external: list | None = None
) -> dict:
    """No scoring option. Models must be complete before preparing any rollout."""
    cold.separate(root, [parent, packet])
    config, md, req = _setup(parent, packet, external)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, config, code)
        tasks = _tasks(root, pin, md, req)
        hashes = train.execute(run_one, tasks, workers)
        if identity() != code:
            raise ValueError("Prediction sources changed")
        return sealed_write(
            root / "issued.json", _materialize(config, tasks, pin, hashes)
        )


def locked(root: Path, parent: Path, packet: Path, external: list | None = None):
    """Require all issued curves, complete models, same request data and software."""
    config, md, req = _setup(parent, packet, external)
    pin = cold.check_plan(root, config, identity())
    done = sealed_read(root / "issued.json")
    expected = _materialize(config, _tasks(root, pin, md, req), pin)
    if done != dict(expected, artifact_sha256=done["artifact_sha256"]):
        raise ValueError("Issued forecasts changed")
    return done, md, req


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--external", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    req = release.read_json(a.external) if a.external else None
    result = issue(a.root, a.fit, a.packet, a.workers, req)
    print(result["mode"], result["artifact_sha256"])


if __name__ == "__main__":
    main()
