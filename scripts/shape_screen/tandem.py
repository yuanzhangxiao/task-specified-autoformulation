"""Two terms at one nominated equation, coupled to preserve a peak response."""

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
    protected,
    response,
    safeguards,
    suite,
)


def nominate(errors, jac, sd, pairs):
    """Optimize on each rank-one peak null space, using only the training events.

    For nonzero peak sensitivities (p,q), a change proportional to (q,-p)
    has zero first-order peak effect. Keep a pair only if the same direction
    protects every designated peak. Clip to protect response RMSE as well.
    """
    if not pairs or len(jac) != len(errors):
        raise ValueError("Expected aligned events and a protected response")
    r = diagnose._weight([a[:, :, None] for a in errors], sd).ravel()
    v = diagnose._weight(jac, sd)
    if not np.isfinite(r).all() or not np.isfinite(v).all():
        raise ValueError("Nonfinite trajectory")
    left, right = np.triu_indices(v.shape[1], 1)
    count = len(left)
    first, second = np.zeros(count), np.zeros(count)
    seen = np.zeros(count, dtype=bool)
    compatible = np.ones(count, dtype=bool)
    tol = 64 * np.finfo(float).eps
    differences = []
    for p in pairs:
        x, y, k = p.on, p.off, p.target
        d = jac[x][:, k] - jac[y][:, k]
        e = errors[x][:, k] - errors[y][:, k]
        differences.append((e[p.start :], d[p.start :]))
        a, b = d[p.peak, left], d[p.peak, right]
        width = np.hypot(a, b)
        mask = (width > 0) & ~seen
        first[mask] = b[mask] / width[mask]
        second[mask] = -a[mask] / width[mask]
        seen |= mask
        compatible &= abs(a * first + b * second) <= tol * width
    allowed = seen & compatible & (first != 0) & (second != 0)
    eligible = np.flatnonzero(allowed)
    best = None
    useful = 0
    # Limit memory even for a large menu. Form responses directly to avoid
    # subtracting nearly equal Gram matrix entries for similar terms.
    for chunk in range(0, len(eligible), 32):
        ids = eligible[chunk : chunk + 32]

        def direction(z, ids=ids):
            return z[:, left[ids]] * first[ids] + z[:, right[ids]] * second[ids]

        col = direction(v)
        energy = np.sum(col**2, axis=0)
        num = col.T @ r
        scale = np.sum(v[:, left[ids]] ** 2 + v[:, right[ids]] ** 2, axis=0)
        gain = np.divide(
            num, energy, where=energy > tol * scale, out=np.zeros_like(num)
        )
        for e, d in differences:
            gain = limits.clip(gain, e, direction(d))
        reduction = gain * (2 * num - gain * energy) / len(errors)
        if not np.isfinite(reduction).all():
            raise ArithmeticError("Nonfinite local gain")
        useful += int(np.sum(reduction > 0))
        j = int(np.argmax(reduction))
        if reduction[j] > 0 and (best is None or reduction[j] > best["reduction"]):
            i = ids[j]
            best = {
                "indices": [int(left[i]), int(right[i])],
                "gains": [float(gain[j] * first[i]), float(gain[j] * second[i])],
                "reduction": float(reduction[j]),
            }
    return {
        "examined": count,
        "eligible": len(eligible),
        "useful": useful,
        "best": best,
    }


def evaluate(
    box, aliases, site, scales, selected, baseline, n, before, bound, fraction
):
    """Replay both additions inside the original typed equation and ordinary guards."""
    gains = np.zeros(len(bound.free))
    gains[selected["indices"]] = np.asarray(selected["gains"]) * fraction
    try:
        curves = [flow.simulate(bound, k, theta=gains)[0] for k in (n, 2 * n)]
        sd = np.array([diagnose._scales(box["rows"])[k] for k in bound.targets])
        delta = diagnose.gap(*curves, sd)
        if not np.isfinite(delta) or delta > 1e-5:
            raise ArithmeticError("Mesh discrepancy")
    except ArithmeticError as exc:
        return {"status": "numerical", "fraction": fraction, "reason": str(exc)}
    obs = diagnose.arrays([r["targets"] for r in box["rows"]], bound.targets)
    info = {"loss": diagnose._mse(curves[1], obs, sd), "fraction": fraction}
    one, two = [
        {"best": info, "gain": a, "binding": b}
        for a, b in zip(selected["gains"], selected["bindings"], strict=True)
    ]
    try:
        interim, first = safeguards.materialize(box["spec"], aliases, site, scales, one)
    except ValueError as exc:
        return info | {"status": "not expressible", "reason": str(exc)}
    both = safeguards.assess(
        box | {"spec": interim}, aliases, site, scales, two, baseline, n
    )
    if "change" not in both:
        return info | both
    final, _ = safeguards.materialize(interim, aliases, site, scales, two)
    check = protected.recheck(box, before, final, n)
    if not check["preserved"] and both["status"] == "eligible for refit":
        both["status"] = "response regression"
    return info | both | check | {"first": first}


def trial(box, record, n, name, tag, blocked, shapes, folder, key):
    rows = box["rows"]
    law = kernels.load(record, [inputs(row) for row in rows])
    j = [v.name for v in law.ports].index(name)
    y, levels, _ = flow.simulate(law, n, theta=np.zeros(len(law.free)))
    sd = np.array([diagnose._scales(rows)[k] for k in law.targets])
    scales = flow.slots(law, levels)
    ref = safeguards.replay(box, box["spec"], n, blocked["base"])
    before = [response._pairs(box, box["spec"], k) for k in (n, 2 * n)]
    pairs = limits.resolve(rows, law.targets, before[-1]["pairs"])
    bound, options = bindings.bind(law, j, scales, shapes)
    pred, jac, _, _ = flow.sensitivities(bound, n)
    if diagnose.gap(y, pred, sd) > 1e-8:
        raise ValueError("Parent mismatch")
    obs = diagnose.arrays([r["targets"] for r in rows], law.targets)
    errors = [a - b for a, b in zip(obs, pred, strict=True)]
    prior = blocked["sites"][name][tag]
    if prior["directions"] != len(options) or prior["index"] is not None:
        raise ValueError("Different one-term study")
    plan = nominate(errors, jac, sd, pairs)
    best = plan["best"]
    if best is None:
        return plan | {"attempts": [], "selected": None}
    best["bindings"] = [options[i] for i in best["indices"]]
    fn = partial(
        evaluate,
        box,
        record["equations"]["symbols"],
        law.ports[j],
        scales,
        best,
        ref,
        n,
        before,
        bound,
    )
    attempts = [
        locks.stage(folder, f"project-{j}-{tag}-{i}", key, partial(fn, step))
        for i, step in enumerate((1.0, 0.5, 0.25))
    ]
    selected = min(
        (i for i, a in enumerate(attempts) if a["status"] == "eligible for refit"),
        key=lambda i: attempts[i]["audit"]["nmse"],
        default=None,
    )
    return plan | {"attempts": attempts, "selected": selected}


def run(root, source, public, archive, single, extra=None):
    parents = assemble.index(source)
    plan = sealed_read(archive / "plan.json")
    summary = sealed_read(archive / "summary.json")
    prior = sealed_read(single / "summary.json")
    detail = sealed_read(single / "plan.json")
    proposals = audit.suggestions(extra, summary, parents) if extra else {}
    if (
        plan["artifact_sha256"] != summary["plan"]
        or plan["code"] != suite.identity()
        or not (plan["training_only"] and detail["training_only"])
        or plan["config"]["parents"] != parents["artifact_sha256"]
        or detail["artifact_sha256"] != prior["plan"]
        or detail["code"] != protected.identity()
        or detail["config"]
        != {"screen": summary["artifact_sha256"], "proposals": proposals}
    ):
        raise ValueError("Inconsistent inputs")
    with _lock(root):
        pin = locks.pin(
            root,
            {"one": prior["artifact_sha256"]},
            {
                "driver": content_hash(Path(__file__).read_text()),
                "single": protected.identity(),
            },
        )
        results = {}
        for name, item in prior["tasks"].items():
            if item["status"] != "checked":
                continue
            ref = parents["tasks"][name]
            record, rows, _ = assemble.load(source, public, name, ref)
            tag = ref["public"]
            packet, _ = assemble.read_public(public / name, tag)
            screen = sealed_read(archive / tag / "report.json")
            if screen["artifact_sha256"] != summary["tasks"][name]["digest"]:
                raise ValueError("Unmatched resolution")
            n = screen["value"]["screens"][-1]["parts"]
            box = safeguards.case(record, rows, packet)
            folder = root / tag
            with _lock(folder):
                for i, (site, data) in enumerate(item["sites"].items()):
                    for arm, one in data.items():
                        if one["index"] is not None:
                            continue
                        shapes = (
                            tuple(proposals[name]["forms"])
                            if extra
                            else {"starter": search.SEED, "extra": search.CURVES}[arm]
                        )
                        key = content_hash([pin, tag, site, arm])
                        fn = partial(
                            trial, box, record, n, site, arm, item, shapes, folder, key
                        )
                        out = locks.stage(folder, f"pair-{i}-{arm}", key, fn)
                        results.setdefault(name, {}).setdefault(site, {})[arm] = out
                        print(
                            name, site, arm, out["useful"], out["selected"], flush=True
                        )
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "source", "public", "archive", "single"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--extra", type=Path)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
