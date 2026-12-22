"""Try a further small structural repair only after the second refit fails."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts.coupled_revision import protocol, records
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import detached, policy, run, search

from . import cohort, depth, experiment, features, fit, select

PLAN = Path("docs/PHASE_C_FEATURE_SECOND_EDIT.md")


def identity() -> dict:
    return {
        "code": detached._digest(Path(__file__)),
        "protocol": detached._digest(PLAN),
        "base": depth.identity(),
    }


def _available(previous: dict) -> str:
    if previous["first"] is None:
        return "no_supported_first"
    if previous["search"]["selected"] is not None:
        return "prior_decision"
    return "eligible"


def _trials(groups, refits, build):
    """Reuse the exact coefficient pass. Pay only for additional term and route fits."""
    if refits["selected"]:
        raise ValueError("Cannot continue from a selected refit")
    tried = {}

    def fetch(i, mode, objective):
        tag = select.tag(i, mode, objective)
        tried[tag] = build(tag, groups[i], mode, objective)
        return tried[tag]

    top = groups[: select.POLICIES["refit"].breadth]
    prior = select.decide(top, fetch, 0.0, "refit")
    records.same(prior, refits, "Changed previous refits")

    def cached(i, mode, objective):
        tag = select.tag(i, mode, objective)
        if tag in tried:
            return tried[tag]
        return fetch(i, mode, objective)

    all_fits = select.decide(top, cached, 0.0, depth.SOURCE)
    extra = [t for t in all_fits["slots"] if t not in prior["slots"]]
    calls = sum(tried[k]["calls"] for k in extra)
    if (
        len(extra) > 6
        or calls > len(extra) * select.trial.LIMIT
        or calls + prior["work"]["calls"] != all_fits["work"]["calls"]
    ):
        raise ValueError("Exceeded continuation budget")
    return {"extra": extra, "calls": calls, "winner": all_fits["selected"]}


def _check(base, proof, group, current, references, initial, coarse, grid, chosen):
    """Repeat numerical checks directly against both prior decisions."""
    rule = chosen["rule"]
    cohort._check_cost(current, rule, chosen["mode"])
    if policy.cost(rule)[2] > 3 or len(rule["model"]["terms"]) > 2:
        raise ValueError("Exceeded total edit limit")
    payload = experiment._inspect(
        base, proof, chosen, references, coarse, grid, group, False
    )
    local = experiment._bind(base, proof, rule)
    after, secondary, support = depth._screen(local, grid, payload, references, coarse)
    fine = after["review"]["report"]
    old = references[-2]
    reasons = features.guard(old, fine)
    reasons.extend("check/" + s for s in features.guard(initial, secondary))
    support.update(
        original_fine=depth.removal(old, fine),
        original_check=depth.removal(initial, secondary),
    )
    for name, evidence in support.items():
        if not evidence["supported"]:
            reasons.append("unsupported/" + name)
    return {
        "support": support,
        "reasons": reasons,
        "outcome": "retain" if reasons else "edit",
        "model": None if reasons else payload,
    }


def _continue(panel, name, first, previous, prior_dir, folder, key):
    state = _available(previous)
    if state != "eligible":
        return {"outcome": state}
    screen = sealed_read(prior_dir / "ranking.json")["value"]
    groups = screen["groups"]
    refits = previous["search"]
    if not refits["slots"]:
        if any(g["misses"] >= 2 for g in groups):
            raise ValueError("Missing second refit")
        return {"outcome": "no_recurrence"}
    saved, _, proof, base, anchors = experiment.baseline(
        panel.root,
        panel.public,
        name,
        panel.refs[name],
        panel.prior["plan"],
        panel.prior["tasks"][name],
    )
    base, _, proof, _, refs, original = experiment.restore(
        base, proof, saved, anchors, False
    )
    grid = saved["prefix"]["grid"]
    material = first["choices"][previous["first"]]
    study = experiment._bind(base, proof, material["rule"])
    current, coarse, deletion = depth._screen(study, grid, material, refs, original)
    records.same(deletion, previous["deletion"], "Changed first comparison")
    refs.append(current["review"]["report"])
    job = search.Search(study, folder, key, grid)

    def attempt(tag, group, mode, objective):
        if mode == "refit":
            if tag not in refits["slots"]:
                raise ValueError("Missing coefficient receipt")
            val = sealed_read(prior_dir / (tag + ".json"))
            if val["artifact_sha256"] != previous["receipts"][tag]:
                raise ValueError("Different coefficient receipt")
            return val["value"]
        return job.save(
            tag,
            [previous["artifact_sha256"], group],
            lambda: fit.attempt(
                study,
                grid,
                current,
                refs,
                coarse,
                group,
                mode,
                objective,
                "continuation-" + tag,
            )
            | {"tag": tag},
        )

    data = _trials(groups, refits, attempt)
    pick = data["winner"]
    if not pick:
        return data | {"outcome": "no_winner"}
    return data | _check(
        base, proof, screen, current, refs, original, coarse, grid, pick
    )


def _task(panel, name, prior_dir, baseline, dest, pin):
    _, first, _, _ = cohort.case(panel, name)
    previous = depth.read(panel, prior_dir, baseline, name)
    if previous["source"] != first["artifact_sha256"]:
        raise ValueError("Different first pass")
    ref = panel.refs[name]
    folder, key = protocol.assignment(dest, pin, ref)
    prev = protocol.assignment(prior_dir, baseline["plan"], ref)[0]
    with _lock(folder):
        if not (folder / "decision.json").exists():
            more = _continue(panel, name, first, previous, prev, folder, key)
            sealed_write(
                folder / "decision.json",
                locks.plain(
                    {
                        "key": key,
                        "source": previous["artifact_sha256"],
                        "receipts": run.receipts(folder),
                        **more,
                    }
                ),
            )
        row = run.check_folder(folder, key)
        if row["source"] != previous["artifact_sha256"] or set(row["receipts"]) != set(
            row.get("extra", [])
        ):
            raise ValueError("Different continuation inputs or fits")
    print(name, row["outcome"], len(row["receipts"]), flush=True)
    return (
        row["artifact_sha256"],
        row["outcome"],
        len(row["receipts"]),
        row.get("calls", 0),
    )


def extend(root, public, dest, panel_name, workers):
    """Only the named training subset is passed to the fit processes."""
    if (
        workers < 1
        or not panel_name.isascii()
        or not panel_name.replace("-", "").isalnum()
    ):
        raise ValueError("Invalid worker count or panel name")
    panel = cohort.read(root, public, dest / panel_name)
    prior = dest / "depth" / panel_name
    baseline = depth.extend(panel, prior, workers)
    experiment_dir = dest / "continuation" / panel_name
    cold.separate(experiment_dir, [root, public, panel.dest, prior])
    with _lock(experiment_dir):
        code = identity()
        cfg = {"depth": baseline["artifact_sha256"]}
        pin = locks.pin(experiment_dir, cfg, code)
        tasks = execute(
            _task,
            {
                name: (panel, name, prior, baseline, experiment_dir, pin)
                for name in panel.refs
            },
            workers,
        )
        if code != identity() or baseline != sealed_read(prior / "manifest.json"):
            raise ValueError("Continuation or prefix changed")
        return sealed_write(
            experiment_dir / "manifest.json",
            {
                "plan": pin,
                "tasks": {name: r[0] for name, r in tasks.items()},
                "outcomes": dict(Counter(r[1] for r in tasks.values())),
                "fits": sum(r[2] for r in tasks.values()),
                "calls": sum(r[3] for r in tasks.values()),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "public", "dest"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--panel-name", required=True)
    cli.add_argument("--workers", type=int, default=1)
    record = extend(**vars(cli.parse_args()))
    print({k: record[k] for k in ("fits", "calls", "outcomes")})
