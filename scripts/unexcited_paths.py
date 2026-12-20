"""Construct indistinguishable fitting hypotheses for constant external inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.closed_response import audit, dynamics
from scripts.forecast_all import graph
from scripts.peak_envelope import study

COUNT = 13


def constant(graph: dict, rows: list[dict]) -> dict:
    """Check the actual ramp endpoints used in the proposed ODE."""
    if not rows:
        raise ValueError("Cannot infer a constant from empty training data")
    fixed = {}
    for i, signal in enumerate(graph["external"]):
        name, origin = signal["name"], signal["origin"]
        if all(all(x == origin for x in row["inputs"][name]) for row in rows):
            if any(
                np.any(dynamics.signals(graph, inputs(r))[2][:, 2 + i]) for r in rows
            ):
                raise ValueError("Transformed driver is active")
            fixed[name] = origin
    return fixed


def branches(model: dict, name: str):
    """Vary both signs in the declared coefficient box on every output port."""
    g = model["graph"]
    ix = [p["name"] for p in g["external"]].index(name)
    if g["ports"][ix]:
        raise ValueError("Expected a previously inactive external input")
    for k, target in enumerate(g["targets"]):
        ports = [list(p) for p in g["ports"]]
        ports[ix] = [k]
        edited = g | {"ports": ports}
        key = f"drive{ix}_{k}"
        lo, hi = next((a, b) for p, a, b in dynamics.names(edited) if p == key)
        for bound in (lo, hi):
            for j in range(COUNT):
                value = bound * 2.0 ** (-j)
                child = {
                    "graph": edited,
                    "coefficients": model["coefficients"] | {key: value},
                }
                yield {
                    "driver": name,
                    "target": target,
                    "gain": value,
                    "index": j,
                    "model": child,
                }


def verify_replay(design, curves, model, scales):
    replay = dynamics.simulate(model, design)
    gap = max(
        val
        for a, b in zip(curves, replay, strict=True)
        for val in study.replay.difference(a, b, scales).values()
    )
    if gap > 1e-10:
        raise ValueError("Unexcited term unexpectedly changed a fitting solution")
    return gap


def alternative_set(fitted: dict, rows: list[dict]) -> dict:
    """Build hypotheses using fitting data alone, including the structural audit."""
    c = fitted["contract"]
    parent = fitted["trials"][fitted["choices"]["protected"]]["model"]
    fixed = constant(parent["graph"], rows)
    if sorted(fixed) != sorted(c["unvaried"]):
        raise ValueError("Changed excitation record")
    out = {
        "constants": fixed,
        "alternatives": [],
        "refused": [],
        "max_sd": 0.0,
        "unresolved": True,
        "single_additions_only": True,
    }
    if not fixed:
        return out
    events = [inputs(r) for r in rows]
    before = dynamics.simulate(parent, events)
    for name in sorted(fixed):
        for trial in branches(parent, name):
            details = audit.check(c, trial["model"])
            if not details["eligible"] or details["missing"]:
                out["refused"].append(
                    {"target": trial["target"], "driver": name, "audit": details}
                )
                continue
            if trial["index"] in (0, COUNT - 1):
                gap = verify_replay(events, before, trial["model"], c["scales"])
                out["max_sd"] = max(out["max_sd"], gap)
            out["alternatives"].append(trial)
    return out | {"contract": c, "reference": parent}


def _worker(out, source, path, key, fold, tag, pin):
    fitted = sealed_read(source / key / "decision.json")
    if fitted["artifact_sha256"] != tag or fitted["public"] != fold["public"]:
        raise ValueError("Changed parent")
    if not fitted["choices"].get("protected"):
        return key, None
    rows = study.parents.complement(path, fold)[1]
    with _lock(out / key):
        result = study.locks.stage(
            out / key,
            "result",
            content_hash([tag, pin, rows]),
            lambda: alternative_set(fitted, rows),
        )
    return key, content_hash(result) if result["constants"] else None


def scenario(model, e, c):
    """Preserve warnings and verification failures instead of silently dropping runs."""
    try:
        independent = study.replay.pulse(model, e)
        history = {}
        for factor in (4, 8, 16, 32):
            y = dynamics.simulate(model, [e], factor=factor)[0]
            if not all(np.isfinite(x).all() for x in y.values()):
                history[str(factor)] = None
                continue
            gap = max(study.replay.difference(y, independent, c["scales"]).values())
            history[str(factor)] = gap
            if gap <= 1e-3:
                return {
                    "predicted": y,
                    "gap": gap,
                    "resolution": history,
                    "domains": graph.domain_issues([y], c["domains"]),
                }
        return {"failure": "Inadequate mesh agreement", "resolution": history}
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        return {"failure": str(exc)}


def _issue(root, key, requests, stamp, plan):
    d = sealed_read(root / key / "result.json")["value"]
    if content_hash(d) != stamp:
        raise ValueError("Changed sensitivity panel")

    def launch():
        records = {}
        for idx, e in requests.items():
            active = [
                name
                for name, c in d["constants"].items()
                if any(v != c for v in e["inputs"][name])
            ]
            if not active:
                continue
            c = d["contract"]
            records[idx] = {
                "reference": scenario(d["reference"], e, c),
                "active": active,
                "scenarios": [
                    {s: x[s] for s in ("target", "driver", "gain", "index")}
                    | scenario(x["model"], e, c)
                    for x in d["alternatives"]
                    if x["driver"] in active
                ],
            }
        return records

    with _lock(root / key):
        rec = study.locks.stage(
            root / key, "issued", content_hash([key, requests, stamp, plan]), launch
        )
    return key, content_hash(rec)


def _score(row, issue, scales):
    cases = issue["scenarios"]
    usable = [a for a in cases if "predicted" in a and not a["domains"]]
    if "predicted" not in issue["reference"]:
        raise ValueError("Reference could not be simulated")
    ref = issue["reference"]["predicted"]
    target = {}
    for y, v in row["targets"].items():

        def peaks(curve, name=y, obs=v):
            z = study.landmarks.compare(row["time"], obs, curve[name], scales[name])
            return {
                "predicted": [q["time"] for q in z["predicted"]],
                "observed": [q["time"] for q in z["observed"]],
                "error": z["error"],
            }

        channel = [
            {s: a[s] for s in ("target", "driver", "gain", "index")}
            | peaks(a["predicted"])
            for a in usable
        ]
        spread = np.ptp([q["predicted"][y] for q in usable], axis=0) if usable else None
        target[y] = {
            "reference": peaks(ref),
            "hypotheses": channel,
            "max_spread": None if spread is None else float(spread.max()),
        }
    return {
        "n": len(cases),
        "eligible": len(usable),
        "failed": sum("failure" in a for a in cases),
        "max_dop_gap": max(
            [issue["reference"]["gap"]] + [a["gap"] for a in cases if "gap" in a]
        ),
        "targets": target,
    }


def run(root, source, paths, workers):
    if root.resolve().is_relative_to(
        source.resolve()
    ) or source.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a new output directory")
    study.compact.panel.valid(root, paths)

    def identity():
        return {
            "code": content_hash(Path(__file__).read_text()),
            "helpers": study.identity(),
        }

    with _lock(root):
        code = identity()
        parent = study.compact.verify(source, paths)
        plan = study.locks.pin(root, {"source": parent["artifact_sha256"]}, code)
        jobs = []
        for p in sorted(paths):
            for fold, split in study.parents.manifest([p])[p.name].items():
                key = p.name + "/" + fold
                jobs.append((root, source, p, key, split, parent["records"][key], plan))
        selected = study._execute(workers, _worker, jobs)
        lock = sealed_write(
            root / "decisions.json",
            {"plan": plan, "records": selected, "tasks": len(jobs)},
        )
        print("locked", lock["artifact_sha256"], flush=True)
        calls = [
            (root, k, req, selected[k], lock["artifact_sha256"])
            for k, _, _, req in study.roster.jobs(paths)
            if k in selected
        ]
        stamps = study._execute(workers, _issue, calls)
        if (
            selected.keys() != stamps.keys()
            or code != identity()
            or parent != study.compact.verify(source, paths)
        ):
            raise ValueError("Different model or incomplete record")
        frozen = sealed_write(
            root / "forecasts.json",
            {"proposals": lock["artifact_sha256"], "records": stamps},
        )
        print("issued", frozen["artifact_sha256"], flush=True)
        reports = {}
        for label in sorted(selected):
            p = next(p for p in paths if label.split("/")[0] == p.name)
            rows = {r["trajectory_id"]: r for r in study.release.packet(p)[1]}
            choices = sealed_read(root / label / "result.json")["value"]
            item = sealed_read(root / label / "issued.json")["value"]
            if (
                content_hash(item) != stamps[label]
                or content_hash(choices) != selected[label]
            ):
                raise ValueError("Changed hypotheses")
            reports[label] = {
                "fitting_gap": choices["max_sd"],
                "n": len(choices["alternatives"]),
                "events": {
                    i: _score(rows[i], record, choices["contract"]["scales"])
                    for i, record in item.items()
                },
            }
        return sealed_write(
            root / "scores.json",
            {"issued": frozen["artifact_sha256"], "records": reports},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    print(run(args.root, args.source, args.paths, args.workers)["artifact_sha256"])
