"""Secondary resolution study. Original decisions and reported failures stay intact."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.bounded_readout import panel, refit, score
from scripts.cross_response import parents
from scripts.graph_findings import replay
from scripts.graph_release import locks, release

from . import resolution


def identity():
    return {
        "matched": panel.identity(),
        "scripts": {
            p.name: content_hash(p.read_text())
            for p in [*Path(__file__).parent.glob("*.py"), Path(replay.__file__)]
        },
    }


def _recover(group, rows, initial, stages):
    """Resolution checks cannot move any coefficient."""
    f = refit.FAMILIES[group]
    src, target, scales, raw = f.prepare(rows)
    events, orientation = f.phase._oriented(raw)
    if (src, target, scales, list(orientation)) != tuple(
        initial[k] for k in ("input", "target", "scales", "orientation")
    ):
        raise ValueError("Inconsistent training normalization")
    if stages:
        if any("point" not in step for step in stages) or len(stages) != len(
            refit.SCHEDULE
        ):
            return {"failure": "No complete refit point"}
        p = np.array(stages[-1]["point"])
    else:
        p = refit.point(f, initial)
    try:
        audit = resolution.assess(group, events, p)
    except (ArithmeticError, ValueError) as exc:
        return {"failure": str(exc)}
    model = f._seal(
        {
            **{k: v for k, v in initial.items() if k != "artifact_sha256"},
            "audit": audit,
            "route": "refined_mesh",
            "training_nmse": audit["training_nmse"],
            "parameters": dict(zip(f.NAMES, p.tolist(), strict=True)),
            "optimizer": {
                "selection": audit["selection"],
                "from": initial["artifact_sha256"],
                "stages": stages,
            },
            "work": {
                **initial["work"],
                "additional_evaluations": sum(s["nfev"] for s in stages),
            },
            "converged": stages[-1]["converged"] if stages else initial["converged"],
        }
    )
    return {"model": model, "evidence": refit.audit(events, f, model)}


def _one(root, label, plan, rows, decision):
    archive = decision["records"]
    dest = root / label
    records = {}
    with _lock(dest):
        for key, item in sorted(archive.items()):
            arm, kind = key.split("-")
            stages = (
                []
                if arm == "initial"
                else (
                    item["stages"]
                    if "failure" in item
                    else item["model"]["optimizer"]["stages"]
                )
            )
            initial = archive["initial-" + kind]["model"]
            pin = content_hash([plan, label, key, item, initial["artifact_sha256"]])

            def calc(k=kind, m=initial, s=stages):
                return _recover(k, rows, m, s)

            out = locks.stage(dest, key, pin, calc)
            if (
                "model" in item
                and "model" in out
                and item["model"]["parameters"] != out["model"]["parameters"]
            ):
                raise ValueError("Parameters changed during replay")
            records[key] = {**out, "initial_failure": item.get("failure")}
        value = {"records": records, "chosen": panel.choose(records)}
        sealed_write(dest / "decision.json", {"plan": plan, "value": value})
    return label, content_hash(value)


def _pool(workers, func, jobs):
    if workers < 1:
        raise ValueError("Expected positive worker count")
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for q in as_completed([pool.submit(func, *job) for job in jobs]):
            key, v = q.result()
            results[key] = v
            print(len(results), len(jobs), key, flush=True)
    return results


def assess(root, source, paths, workers):
    if any(
        root.resolve().is_relative_to(d.resolve())
        or d.resolve().is_relative_to(root.resolve())
        for d in [*paths, source]
    ):
        raise ValueError("Independent output directory required")
    manifest = parents.manifest(paths)
    base = sealed_read(source / "plan.json")
    old = sealed_read(source / "decisions.json")
    if (
        base["config"]["public"] != manifest
        or old["plan"] != base["artifact_sha256"]
        or base["code"] != panel.identity()
    ):
        raise ValueError("Parent study changed")
    with _lock(root):
        code = identity()
        plan = locks.pin(
            root, {"decisions": old["artifact_sha256"], "public": manifest}, code
        )
        jobs = []
        for p in sorted(paths):
            for k, fold in sorted(manifest[p.name].items()):
                name = p.name + "/" + k
                decision = panel.read_decision(source, old, name)
                jobs.append(
                    (root, name, plan, parents.complement(p, fold)[1], decision)
                )
        records = _pool(workers, _one, jobs)
        if code != identity():
            raise ValueError("Numerical verification changed")
        return sealed_write(root / "decisions.json", {"plan": plan, "records": records})


def _issue(root, label, lock, requests, decision):
    def run():
        output = {}
        for name, event in requests.items():
            arms = {}
            for k, item in decision["records"].items():
                key = k.split("-")[1]
                if "failure" in item:
                    arms[k] = {"failure": item["failure"]}
                    continue
                model = item["model"]
                try:
                    f = resolution.predict(key, model, event)
                    # An independent integrator must confirm every issued curve.
                    alt = replay.loop(model, event, inhibitor=key == "cycle")
                    target = model["target"]
                    gap = float(
                        np.max(abs(alt[target] - np.array(f["values"])))
                        / model["scales"]["output"]
                    )
                    if not np.isfinite(gap) or gap > 1.0e-5:
                        raise ValueError("Independent replay disagrees")
                    arms[k] = {**f, "dop853_gap": gap}
                except (ArithmeticError, ValueError) as exc:
                    arms[k] = {"failure": str(exc)}
            output[name] = {"attempts": arms, "chosen": decision["chosen"]}
        return output

    pin = content_hash([lock, label, requests])
    with _lock(root / label):
        rows = locks.stage(root / label, "forecasts", pin, run)
    return label, content_hash(rows)


def _read(root, paths):
    args = sealed_read(root / "plan.json")
    decisions = sealed_read(root / "decisions.json")
    public = parents.manifest(paths)
    if (
        decisions["plan"] != args["artifact_sha256"]
        or public != args["config"]["public"]
        or identity() != args["code"]
    ):
        raise ValueError("Verification sources differ")
    return public, decisions


def issue(root, paths, workers):
    with _lock(root):
        public, decisions = _read(root, paths)
        lock = decisions["artifact_sha256"]
        jobs = []
        for p in sorted(paths):
            designs = {r["trajectory_id"]: inputs(r) for r in release.packet(p)[1]}
            for k, fold in sorted(public[p.name].items()):
                label = p.name + "/" + k
                decision = panel.read_decision(root, decisions, label)
                ex = {i: designs[i] for i in (fold["omit"] or sorted(designs))}
                jobs.append((root, label, lock, ex, decision))
        result = _pool(workers, _issue, jobs)
        return sealed_write(root / "issued.json", {"lock": lock, "records": result})


def compare(root, paths):
    with _lock(root):
        manifest, lock = _read(root, paths)
        issued = sealed_read(root / "issued.json")
        if issued["lock"] != lock["artifact_sha256"]:
            raise ValueError("Changed fitting lock")
        events = []
        checks = {}
        maximum = 0.0
        for p in sorted(paths):
            data = {r["trajectory_id"]: r["targets"] for r in release.packet(p)[1]}
            for k, fold in sorted(manifest[p.name].items()):
                label = p.name + "/" + k
                decision = panel.read_decision(root, lock, label)
                original = decision["records"]["initial-cycle"]["model"]
                target = original["target"]
                sd = original["scales"]["output"]
                table = sealed_read(root / label / "forecasts.json")["value"]
                if content_hash(table) != issued["records"][label] or set(table) != set(
                    fold["omit"] or data
                ):
                    raise ValueError("Different forecasts or omissions")
                detail = {"chosen": decision["chosen"], "fit": {}}
                for j, v in decision["records"].items():
                    if "failure" in v:
                        detail["fit"][j] = {"failure": v["failure"]}
                    else:
                        a = v["model"]["audit"]
                        detail["fit"][j] = {
                            "risk": a["selection"]["risk"],
                            "fit": a["training_nmse"],
                            "radius": v["evidence"]["max_error_bound"],
                            "old_error": v["initial_failure"],
                            "maximum_factor": max(r["factor"] for r in a["mesh"]),
                            "gap": max(r["successive_maxima"][-1] for r in a["mesh"]),
                        }
                checks[label] = detail
                for i, e in table.items():
                    if decision["chosen"] != e["chosen"] or set(e["attempts"]) != set(
                        decision["records"]
                    ):
                        raise ValueError("Changed scoring set")
                    truth = np.array(data[i][target])
                    scores = {}
                    for arm, out in e["attempts"].items():
                        scores[arm] = None
                        if "failure" in out:
                            continue
                        y = np.array(out["values"])
                        if (
                            y.shape != truth.shape
                            or y[0] != truth[0]
                            or not np.isfinite(y).all()
                        ):
                            raise ValueError("Invalid trajectory")
                        maximum = max(maximum, out["dop853_gap"])
                        scores[arm] = float(np.mean(((y[1:] - truth[1:]) / sd) ** 2))
                    scores.update({a: scores[b] for a, b in e["chosen"].items()})
                    events.append(
                        {"packet": p.name, "fold": k, "event": i, "scores": scores}
                    )
        summary = {
            p.name: score.summarize(
                [e for e in events if e["packet"] == p.name and e["fold"] != "full"]
            )
            for p in paths
        }
        return sealed_write(
            root / "scores.json",
            {
                "issued": issued["artifact_sha256"],
                "folds": checks,
                "dop853_gap": maximum,
                "events": events,
                "summary": summary,
            },
        )
