"""Lock every training decision before sending any new requests to a graph."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_choice import policy, study
from scripts.graph_extrapolation import train as runner
from scripts.graph_findings import replay
from scripts.graph_panel import freeze
from scripts.graph_release import locks

from . import diagnostics, fit, graph, sites, solver


def identity():
    return {
        "experiment": "one-hidden-speed-v1",
        "parent": content_hash(study.identity()),
        "budget": [list(q) for q in fit.BUDGET],
        "code": {
            p.parent.name + "/" + p.name: content_hash(p.read_text())
            for p in (
                Path(module.__file__)
                for module in (
                    diagnostics,
                    fit,
                    graph,
                    sites,
                    solver,
                    runner,
                    replay,
                    parents,
                    locks,
                )
            )
        },
        "train": content_hash(Path(__file__).read_text()),
    }


def schedule(screen):
    """The unadjusted alternative is diagnostic and never enters selection."""
    ids = {"refit": None}
    for key in ("profile", "raw"):
        index = screen["choices"][key]
        if index is not None:
            ids.setdefault("edit-" + str(index), index)
    return ids


def model(g, point, check, identifier):
    return {
        "point": list(map(float, point)),
        "site": identifier,
        "parent": content_hash(g.model),
        "assessment": "unresolved",
        **check,
    }


def decide(attempts, screen):
    """Equal cap for both fitted arms. Ties go to the original equations."""
    result = {"parent": "parent", "refit": "refit"}
    for key in ("raw", "profile"):
        value = screen["choices"][key]
        result[key] = "refit" if value is None else f"edit-{value}"
    for key in ("refit", "raw", "profile"):
        if attempts[result[key]]["failed"]:
            result[key] = "parent"
    best = "parent"
    for k in (result["refit"], result["profile"]):
        r = attempts[k]
        if (
            k != "parent"
            and r["decision"]["accepted"]
            and r["scores"]["nmse"] < attempts[best]["scores"]["nmse"]
        ):
            best = k
    result["selected"] = best
    return result


def _trial(g, rows, scales, domains, contract, old, identifier):
    edits = [] if identifier is None else [g.candidates()[identifier]]
    trial = fit.optimize(g, rows, scales, edits)
    if trial["failed"]:
        return trial
    point = trial["point"]
    try:
        new, check = diagnostics.measure(
            g, rows, scales, domains, contract, point, edits
        )
    except ArithmeticError as error:
        return {**trial, "failed": True, "verification": str(error)}
    return {
        **trial,
        **model(g, point, check, identifier),
        "decision": diagnostics.compare(old, new, check["checks"]["eligible"]),
    }


def revise(root, g, rows, scales, domains, contract, stamp):
    """Caller supplies a lock and a key that binds all inputs."""
    screen = locks.stage(
        root, "sensitivities", stamp, lambda: fit.screen(g, rows, scales)
    )
    a = g.init(0)
    old, check = diagnostics.measure(g, rows, scales, domains, contract, a, [])
    attempts = {"parent": {**model(g, a, check, None), "failed": False}}
    for tag, index in schedule(screen).items():
        attempts[tag] = locks.stage(
            root,
            tag,
            content_hash([stamp, screen, tag]),
            lambda i=index: _trial(g, rows, scales, domains, contract, old, i),
        )
    return {
        "training_only": True,
        "kind": g.kind,
        "graph": g.model,
        "binding": stamp,
        "scales": scales,
        "domains": domains,
        "screen": screen,
        "attempts": attempts,
        "methods": decide(attempts, screen),
    }


def candidates(source, base, compact, tag):
    """Apply to both admitted feedback graphs, or the compact response graph."""
    parent, proposal, choice = policy.restore(source / tag, base / tag, compact / tag)
    name = choice["name"]
    if name not in ("compact", "cycle"):
        raise ValueError("Unsupported graph")
    models = {name: choice["model"]}
    if name == "cycle":
        models["oscillator"] = parent["stable"]
    return (
        choice,
        models,
        proposal["contract"],
        parent["decision"]["scales"],
        parent["ctx"]["fit"]["channel_scope"]["domains"],
    )


def _worker(root, source, base, compact, path, key, spec, plan, digest):
    tag = path.name + "/" + key
    _, rows = parents.complement(path, spec)
    choice, models, contract, scales, domains = candidates(source, base, compact, tag)
    if choice["public"] != spec["public"] or choice["artifact_sha256"] != digest:
        raise ValueError("Parent does not match fitting subset")
    records = {}
    for kind, model_data in sorted(models.items()):
        dest = root / tag / kind
        stamp = content_hash([plan, tag, kind, digest, model_data])
        with _lock(dest):
            data = locks.stage(
                dest,
                "decision",
                stamp,
                lambda m=model_data, k=kind, q=stamp, d=dest: revise(
                    d, graph.Graph(k, m), rows, scales, domains, contract, q
                ),
            )
            if (
                data["kind"] != kind
                or data["graph"] != model_data
                or not data["training_only"]
                or data["methods"] != decide(data["attempts"], data["screen"])
            ):
                raise ValueError("Bad training record")
            records[kind] = content_hash(data)
        print("locked", tag, kind, data["methods"], flush=True)
    return tag, records


def plan(root, source, base, compact, paths):
    for other in source, base, compact:
        freeze._independent(root, other, paths)
    parent = study.verify(source, base, compact, paths)
    manifest = parents.manifest(paths)
    jobs = {}
    for p in sorted(paths):
        for key, spec in sorted(manifest[p.name].items()):
            tag = p.name + "/" + key
            info = sealed_read(source / tag / "choice.json")
            if info["artifact_sha256"] != parent["records"][tag]:
                raise ValueError("Different choice")
            if info["name"] in ("compact", "cycle"):
                jobs[tag] = (p, key, spec, info["artifact_sha256"])
    if not jobs:
        raise ValueError("No supported time scales")
    info = {
        "input": parent["artifact_sha256"],
        "records": parent["records"],
        "active": sorted(jobs),
    }
    with _lock(root):
        stamp = locks.pin(root, info, identity())
    return stamp, jobs


def run(root, source, base, compact, paths, workers):
    pin, jobs = plan(root, source, base, compact, paths)
    work = [
        (root, source, base, compact, p, key, spec, pin, digest)
        for p, key, spec, digest in jobs.values()
    ]
    records = runner.execute(_worker, work, workers)
    if set(records) != set(jobs):
        raise ValueError("Incomplete study")
    with _lock(root):
        return sealed_write(root / "models.json", {"plan": pin, "models": records})


def parser():
    cmd = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "base", "compact"):
        cmd.add_argument("--" + name, required=True, type=Path)
    cmd.add_argument("--workers", type=int, default=1)
    cmd.add_argument("paths", nargs="+", type=Path)
    return cmd


if __name__ == "__main__":
    print(run(**vars(parser().parse_args()))["artifact_sha256"])
