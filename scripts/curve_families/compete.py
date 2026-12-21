"""Exploratory ablation of stopping after the first feasible one-term nomination.

Reuse unchanged decisions when all single coefficients were blocked. Otherwise
compare the projected improvement of the previous single term with the best
peak-preserving pair before testing either by rollout. No outcome determines
which candidate to simulate.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.shape_screen import (
    assemble,
    bindings,
    diagnose,
    flow,
    kernels,
    limits,
    response,
    safeguards,
    tandem,
)
from scripts.shape_screen.review import summary

from . import joint


def nominate(errors, jac, sd, pairs) -> dict:
    """Compare full training reductions in the same first-order approximation."""
    one = limits.nominate(errors, jac, sd, pairs)
    two = tandem.nominate(errors, jac, sd, pairs)
    single = 0.0
    i = one["index"]
    if i is not None:
        residual = diagnose._weight([x[:, :, None] for x in errors], sd).ravel()
        delta = diagnose._weight(jac, sd)[:, i] * one["gain"]
        single = float((2 * residual - delta) @ delta / len(errors))
        if not np.isfinite(single):
            raise ArithmeticError("Invalid linearized single-term change")
    paired = 0.0 if two["best"] is None else two["best"]["reduction"]
    margin = 64 * np.finfo(float).eps * max(abs(single), abs(paired))
    choice = "none" if i is None else "one"
    if paired > 0 and paired - single > margin:
        choice = "two"
    return {
        "choice": choice,
        "one": one,
        "two": two,
        "single_reduction": single,
        "paired_reduction": paired,
    }


def _run(box, record, entry, forms, source, folder, pin):
    """Retain the earlier single direction and compare before using saved outcomes."""
    rows = box["rows"]
    n, j = entry["parts"], entry["port"]
    law = kernels.load(record, [inputs(row) for row in rows])
    if law.ports[j].name != entry["location"]:
        raise ValueError("Different equation location")
    y, levels, _ = flow.simulate(law, n, theta=np.zeros(len(law.free)))
    sd = np.array([diagnose._scales(rows)[k] for k in law.targets])
    scales = flow.slots(law, levels)
    before = [response._pairs(box, box["spec"], k) for k in (n, 2 * n)]
    prepared = [limits.resolve(rows, law.targets, v["pairs"]) for v in before]
    if not prepared[1] or prepared[0] != prepared[1]:
        raise ValueError("Different constraints across resolutions")
    bound, options = bindings.bind(law, j, scales, tuple(forms))
    pred, jac, _, _ = flow.sensitivities(bound, n)
    if diagnose.gap(y, pred, sd) > 1e-8:
        raise ValueError("Changed baseline")
    obs = diagnose.arrays([r["targets"] for r in rows], law.targets)
    errors = [a - b for a, b in zip(obs, pred, strict=True)]
    plan = nominate(errors, jac, sd, prepared[1])
    single = source["one"]
    if any(single[k] != v for k, v in plan["one"].items()) or (
        options[single["index"]] != single["binding"]
    ):
        raise ValueError("Earlier single nomination did not reproduce")
    if plan["choice"] != "two":
        return plan | {"trial": single}
    best = plan["two"]["best"]
    best["bindings"] = [options[i] for i in best["indices"]]
    parent = safeguards.replay(box, box["spec"], n, source["base"])
    fn = partial(
        tandem.evaluate,
        box,
        record["equations"]["symbols"],
        law.ports[j],
        scales,
        best,
        parent,
        n,
        before,
        bound,
    )
    attempts = [
        locks.stage(folder, f"rollout-{i}", pin, partial(fn, fraction))
        for i, fraction in enumerate((1.0, 0.5, 0.25))
    ]
    picked = min(
        (i for i, a in enumerate(attempts) if a["status"] == "eligible for refit"),
        key=lambda i: attempts[i]["audit"]["nmse"],
        default=None,
    )
    return plan | {"trial": {"attempts": attempts, "selected": picked}}


def decide(item: dict, work) -> dict:
    """Reuse deterministic paths when the policy cannot affect the nomination."""
    if item["status"] != "checked":
        return {"status": item["status"]}
    if item["one"]["index"] is None:
        chosen = item["two"]
        outcome = {"choice": "two" if chosen["best"] else "none", "trial": chosen}
    else:
        outcome = work()
    trial = outcome["trial"]
    if len(trial["attempts"]) > 3:
        raise ValueError("Too many nonlinear candidates")
    selected = trial["selected"]
    nmse = item["base"]
    if selected is not None:
        row = trial["attempts"][selected]
        nmse = row["audit"]["nmse"]
        if (
            not row["preserved"]
            or row["status"] != "eligible for refit"
            or not 0 <= nmse < item["base"]
        ):
            raise ValueError("Invalid protected selection")
    return outcome | {"status": "checked", "nmse": nmse}


def study(screen: Path, public: Path, source: Path, root: Path):
    """Replay every coupled menu. Inputs are sealed before comparing the policies."""
    previous, config = summary(source, "")
    batch, _ = summary(screen, "extra", "index")
    parents = assemble.index(screen / "source")
    if (
        config["batch"] != batch["artifact_sha256"]
        or batch["parents"] != parents["artifact_sha256"]
        or sealed_read(source / "plan.json")["code"] != joint.identity()
        or set(previous["tasks"])
        != {n for n, e in batch["tasks"].items() if "label" in e}
    ):
        raise ValueError("Wrong joint study")
    code = {
        "previous": joint.identity(),
        "driver": content_hash(Path(__file__).read_text()),
    }
    with _lock(root):
        pin = locks.pin(root, {"prior": previous["artifact_sha256"]}, code)
        results = {}
        for name, arms in previous["tasks"].items():
            entry = batch["tasks"][name]
            ref = parents["tasks"][name]
            record, rows, _ = assemble.load(screen / "source", public, name, ref)
            packet, _ = assemble.read_public(public / name, ref["public"])
            box = safeguards.case(record, rows, packet)
            results[name] = {}
            for arm, item in arms.items():
                folder = root / ref["public"] / arm
                key = content_hash([pin, name, arm])
                work = partial(
                    _run, box, record, entry, item["forms"], item, folder, key
                )
                with _lock(folder):
                    fn = partial(decide, item, work)
                    solution = locks.stage(folder, "result", key, fn)
                    results[name][arm] = solution
                print(
                    entry["label"],
                    arm,
                    solution.get("choice"),
                    solution.get("nmse"),
                    flush=True,
                )
        if code["previous"] != joint.identity() or code["driver"] != content_hash(
            Path(__file__).read_text()
        ):
            raise ValueError("Implementation changed during the study")
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("screen", "public", "source", "root"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(study(**vars(cli.parse_args()))["artifact_sha256"])
