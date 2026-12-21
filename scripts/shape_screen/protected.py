"""Re-rank proposed terms at the nominated equation, protecting rare responses."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.curve_families import search
from scripts.graph_release import locks

from . import (
    assemble,
    audit,
    bindings,
    diagnose,
    flow,
    kernels,
    limits,
    response,
    safeguards,
    suite,
)


def recheck(box, before, spec, n):
    """Compare accuracy under the actual equations at both integration resolutions."""
    after = [response._pairs(box, spec, k) for k in (n, 2 * n)]
    assessment = response.compare(before, after)
    pairs = [v for v in assessment["pairs"] if v["mandatory"]]
    if not pairs:
        raise ValueError("Missing protected response")
    passes = all(
        p["still_adequate"] and "worse" not in (p["peak_error"], p["response_error"])
        for p in pairs
    )
    return {"preserved": passes, "protected": pairs}


def evaluate(box, aliases, site, scales, item, baseline, n, before, bound, fraction):
    """Check the achieved change including all the previous numerical safeguards."""
    gain = np.zeros(len(bound.free))
    gain[item["index"]] = item["gain"] * fraction
    try:
        curves = [flow.simulate(bound, k, theta=gain)[0] for k in (n, 2 * n)]
        sd = np.array([diagnose._scales(box["rows"])[k] for k in bound.targets])
        delta = diagnose.gap(*curves, sd)
        if not np.isfinite(delta) or delta > 1e-5:
            raise ArithmeticError("Mesh discrepancy")
    except ArithmeticError as exc:
        return {"fraction": fraction, "status": "numerical", "reason": str(exc)}
    obs = diagnose.arrays([row["targets"] for row in box["rows"]], bound.targets)
    loss = diagnose._mse(curves[1], obs, sd)
    info = {"loss": loss, "fraction": fraction}
    proposal = item | {"best": info}
    check = safeguards.assess(box, aliases, site, scales, proposal, baseline, n)
    if "change" not in check:
        return info | check
    amended, _ = safeguards.materialize(box["spec"], aliases, site, scales, proposal)
    result = recheck(box, before, amended, n)
    if not result["preserved"] and check["status"] == "eligible for refit":
        check["status"] = "response regression"
    return info | check | result


def examine(box, aliases, law, j, n, baseline, before, pairs, families, checkpoint):
    """Use only old equation arguments and existing single-coefficient trial sizes."""
    site = law.ports[j]
    parent, levels, _ = flow.simulate(law, n, theta=np.zeros(len(law.free)))
    scales = flow.slots(law, levels)
    bound, options = bindings.bind(law, j, scales, families)
    y, jac, _, _ = flow.sensitivities(bound, n)
    rows = box["rows"]
    obs = diagnose.arrays([row["targets"] for row in rows], law.targets)
    sd = np.array([diagnose._scales(rows)[k] for k in law.targets])
    if diagnose.gap(parent, y, sd) > 1e-8:
        raise ValueError("Zero coefficient changed the forecast")
    errors = [a - b for a, b in zip(obs, y, strict=True)]
    choice = limits.nominate(errors, jac, sd, pairs)
    if choice["index"] is None:
        return choice | {"attempts": [], "selected": None}
    choice["binding"] = options[choice["index"]]
    fn = partial(
        evaluate, box, aliases, site, scales, choice, baseline, n, before, bound
    )
    attempts = [
        checkpoint(i, partial(fn, step)) for i, step in enumerate((1.0, 0.5, 0.25))
    ]
    selected = min(
        (i for i, a in enumerate(attempts) if a["status"] == "eligible for refit"),
        key=lambda i: attempts[i]["audit"]["nmse"],
        default=None,
    )
    return choice | {"attempts": attempts, "selected": selected}


def replay(folder, key, choice, packet, spec, rows, n, supplied):
    box = safeguards.case(spec, rows, packet)
    law = kernels.load(spec, [inputs(row) for row in rows])
    before = [response._pairs(box, box["spec"], k) for k in (n, 2 * n)]
    pairs = limits.resolve(rows, law.targets, before[-1]["pairs"])
    if not pairs:
        return {"status": "no adequate mandatory comparison"}
    if pairs != limits.resolve(rows, law.targets, before[0]["pairs"]):
        return {"status": "unresolved parent"}
    ref = safeguards.replay(box, box["spec"], n, choice["comparisons"]["keep"]["mean"])
    aliases = spec["equations"]["symbols"]
    store = {}
    for i, site in enumerate(law.ports):
        if site.name not in choice["sites"] or site.mode not in ("rate", "algebraic"):
            continue
        menus = {"starter": search.SEED, "extra": search.CURVES}
        if supplied is not None:
            if supplied["location"] != site.name or supplied["port"] != i:
                raise ValueError("Mismatched proposal")
            if not supplied["forms"]:
                return {"status": "no admissible proposal"}
            menus = {"proposed": tuple(supplied["forms"])}
        reports = {}
        for tag, forms in menus.items():
            prefix = f"equation-{i}-{tag}"

            def save(step, work, prefix=prefix):
                return locks.stage(folder, f"{prefix}-{step}", key, work)

            action = partial(
                examine, box, aliases, law, i, n, ref, before, pairs, forms, save
            )
            reports[tag] = locks.stage(folder, prefix, key, action)
        store[site.name] = reports
    return {
        "status": "checked" if store else "no eligible equation",
        "base": ref["nmse"],
        "count": len(pairs),
        "sites": store,
    }


def identity():
    return {
        "previous": audit.identity(),
        "components": {
            Path(p).name: content_hash(Path(p).read_text())
            for p in (__file__, limits.__file__, response.__file__)
        },
    }


def study(root, source, public, archive, extra=None):
    parents = assemble.index(source)
    plan = sealed_read(archive / "plan.json")
    summary = sealed_read(archive / "summary.json")
    if (
        plan["artifact_sha256"] != summary["plan"]
        or plan["code"] != suite.identity()
        or not plan["training_only"]
        or plan["config"]["parents"] != parents["artifact_sha256"]
        or set(summary["tasks"]) != set(parents["tasks"])
    ):
        raise ValueError("Different input decisions")
    proposals = audit.suggestions(extra, summary, parents) if extra else {}
    with _lock(root):
        code = identity()
        config = {"screen": summary["artifact_sha256"], "proposals": proposals}
        pin = locks.pin(root, config, code)
        results = {}
        for name, recommendation in summary["tasks"].items():
            if not recommendation["locations"] or (extra and name not in proposals):
                continue
            ref = parents["tasks"][name]
            model, rows, _ = assemble.load(source, public, name, ref)
            if "variables" not in model["equations"]:
                results[name] = {"status": "other representation"}
                continue
            tag = ref["public"]
            packet, _ = assemble.read_public(public / name, tag)
            screen = sealed_read(archive / tag / "report.json")
            if screen["artifact_sha256"] != recommendation["digest"]:
                raise ValueError("Unmatched decision")
            panel = screen["value"]["screens"][-1]
            key = content_hash([pin, name, ref, recommendation])
            folder = root / tag
            work = partial(
                replay,
                folder,
                key,
                panel | {"sites": recommendation["locations"]},
                packet,
                model,
                rows,
                panel["parts"],
                proposals.get(name),
            )
            with _lock(folder):
                results[name] = locks.stage(folder, "result", key, work)
            print(name, results[name]["status"], flush=True)
        if code != identity() or (
            extra and proposals != audit.suggestions(extra, summary, parents)
        ):
            raise ValueError("Study changed while running")
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "public", "archive"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--extra", type=Path)
    print(study(**vars(cli.parse_args()))["artifact_sha256"])
