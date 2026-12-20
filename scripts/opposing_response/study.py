"""Training-only, sealed comparison of sign-constrained saturation edits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study as roster
from scripts.cross_response import parents
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.orion_cycles import model as old
from scripts.orion_cycles import panel
from scripts.orion_feedback.data import Event, event, normalize
from scripts.peak_envelope.study import _execute
from scripts.response_windows import study as windows

from . import field, proposal


def identity():
    return {
        "parent": windows.identity(),
        "other": {
            m.__name__: content_hash(Path(m.__file__).read_text())
            for m in (windows, proposal.fit.resolution, release)
        },
        "package": {
            p.name: content_hash(p.read_text())
            for p in Path(__file__).parent.glob("*.py")
        },
    }


def _work(root, pin, label, rows, model):
    dest = root / label
    with _lock(dest):
        token = content_hash([pin, label, rows, model])

        def step(name, fn):
            def trial():
                try:
                    return fn()
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                    return {"failure": str(exc)}

            try:
                out = locks.stage(dest, name, content_hash([token, name]), trial)
            except ValueError as exc:
                raise RuntimeError("Invalid experiment checkpoint") from exc
            if "failure" in out:
                raise ValueError(out["failure"])
            return out

        result = locks.stage(
            dest, "result", token, lambda: proposal.compare(rows, model, step)
        )
        return label, content_hash(result)


def predict(model, request):
    """Require agreement with an adaptive, input-corner-respecting integration."""
    if model["protocol"] == old.VERSION:
        p = old.predict(model, request)
        other = replay.loop(model, request, inhibitor=True)
        gap = max(
            replay.difference(
                p, other, {model["target"]: model["scales"]["output"]}
            ).values()
        )
    else:
        if (
            content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
            != model["artifact_sha256"]
        ):
            raise ValueError("Unsealed proposal")
        a, b = model["orientation"]
        s = model["scales"]
        if (
            a not in (-1, 1)
            or b not in (-1, 1)
            or min(s["time"], s["input"], s["output"]) <= 0
        ):
            raise ValueError("Invalid scaling")
        key = model["target"]
        raw = event(request, model["input"], key, training=False)
        e = normalize(s, raw)
        x = field.parameters(model)
        signed = Event(e.t, a * e.u, b * e.y)
        z = field.checked(signed, x)[0]
        other = replay.piecewise(
            e.t,
            signed.u,
            [0.0, x[10], x[11], signed.y[0]],
            lambda state, u: field.field(state, float(u[0]), x),
        )
        gap = float(np.max(abs(z - other[1:])))
        values = s["output_origin"] + s["output"] * b * z[:, -1]
        p = {key: [float(raw.y[0]), *values.tolist()]}
    if not np.isfinite(gap) or gap > 1e-3:
        raise ValueError("Independent replay disagrees")
    return p, gap


def _issue(root, label, stamp, lock, requests):
    dest = root / label
    with _lock(dest):
        d = sealed_read(dest / "result.json")["value"]
        if content_hash(d) != stamp:
            raise ValueError("Model changed")

        def run():
            gaps = []
            curves = {}
            for k in sorted(set(d["choices"].values())):
                curves[k] = {}
                for key, request in requests.items():
                    curves[k][key], gap = predict(d["trials"][k]["model"], request)
                    gaps.append(gap)
            return {"choices": d["choices"], "curves": curves, "gap": max(gaps)}

        issued = locks.stage(
            dest, "issued", content_hash([lock, label, stamp, requests]), run
        )
        return label, content_hash(issued)


def run(root, source, paths, workers):
    if (
        not paths
        or len({p.name for p in paths}) != len(paths)
        or workers < 1
        or any(
            q.resolve().is_relative_to(root.resolve())
            or root.resolve().is_relative_to(q.resolve())
            for q in [*paths, source]
        )
    ):
        raise ValueError("Use distinct packet names and a separate output root")
    with _lock(root):
        code = identity()
        manifest, base, tag = panel._load(source, paths)
        pin = locks.pin(root, {"source": tag, "public": manifest}, code)
        jobs = []
        for p in sorted(paths):
            for key, fold in sorted(manifest[p.name].items()):
                model = base[p.name][key]["models"]["stable"]
                if "failure" in model:
                    raise ValueError("No eligible starting loop")
                jobs.append(
                    (
                        root,
                        pin,
                        p.name + "/" + key,
                        parents.complement(p, fold)[1],
                        model,
                    )
                )
        records = _execute(workers, _work, jobs)
        freeze = sealed_write(
            root / "decisions.json", {"plan": pin, "records": records}
        )
        print("locked", freeze["artifact_sha256"], flush=True)
        issued = _execute(
            workers,
            _issue,
            [
                (root, name, records[name], freeze["artifact_sha256"], requests)
                for name, _, _, requests in roster.jobs(paths)
            ],
        )
        if (
            records.keys() != issued.keys()
            or panel._load(source, paths)[2] != tag
            or code != identity()
        ):
            raise ValueError("Incomplete or changed study")
        saved = sealed_write(
            root / "forecasts.json",
            {"fits": freeze["artifact_sha256"], "records": issued},
        )
        return sealed_write(
            root / "scores.json", windows.score(root, paths, freeze, saved)
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    print(run(args.root, args.source, args.paths, args.workers)["artifact_sha256"])
