"""Release every free coefficient of a saved response trial on training events."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import candidate_fitting, fit_protection
from autoformalism.staged_topology import content_hash
from scripts import audit_joint_domain
from scripts import guarded_response as probe
from scripts import run_integrated_training as training
from scripts.run_public_cstr_discovery import checkpoint


def _release(packet, parent, spec, menu, option, budget):
    """Try to preserve the measured pulse as the remaining parameters move."""
    c, train = packet["contract"], packet["train"]
    child = option["spec"]
    warm = child["formula"]["parameters"]
    pair = menu["comparison"]
    steps = max(4, parent["fit"]["rk4_substeps"])
    seed = parent["seed"]
    engine = probe._engine(c, child, train, seed, steps)
    active = np.array(engine.keys)[engine.free].tolist()
    reference = probe._replay(
        probe._engine(c, spec, train, seed, steps), parent["fit"]["parameters"], pair
    )["report"]
    rare = parent["support"]["rare_events"]
    # The two starts use the same nominal dynamics. The second removes the
    # local pulse gains. The optimizer can adjust all free coordinates.
    gains = menu["arms"]["same"]["active"]
    starts = [warm, warm | dict.fromkeys(gains, 0.0)]
    results = []
    for i, start in enumerate(starts):
        shot = probe._solve(engine, reference, warm, start, active, rare, budget)
        p = shot["parameters"]
        r = probe._replay(engine, p, pair) if p is not None else None
        item = {
            "start": i,
            "shot": shot,
            "terminal_matches": shot["terminal_matches"],
            "objective": shot["feature_mse"],
            "violations": ["no usable replay"],
        }
        if r:
            report = r["report"]
            item.update(
                report=report,
                shape=r["shape"],
                training_nmse=report["nmse"],
                violations=fit_protection.violations(reference, report)
                + shot["interval"]["reasons"],
            )
        results.append(item)
    return {
        "active": active,
        "attempts": results,
        "agreement": starts[0] != starts[1]
        and candidate_fitting._agreement(results, 2),
        "calls": sum(a["shot"]["calls"] for a in results),
    }


def run(source: Path, root: Path, task: str, index: int) -> dict:
    """Check one historical parent independently of the new integrated run."""
    if root.resolve().is_relative_to(source.resolve()):
        raise ValueError("Keep diagnostics outside the source rehearsal")
    c, rows, spec, original, _ = audit_joint_domain.load_parent(source, task, index)
    policy = training._policy(2, 1500, guarded=True)
    budget = policy["probe_calls_per_start"]
    packet = {"contract": c, "train": rows}
    with _lock(root):
        code = training._identity()
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "guarded-response-check-1",
                "training_only": True,
                "export": False,
                "code": code,
                "scripts": {
                    p.name: content_hash(p.read_text())
                    for p in (Path(__file__), Path(audit_joint_domain.__file__))
                },
                "task": task,
                "index": index,
                "parent": content_hash(original),
                "calls_per_start": budget,
            },
        )
        key = plan["artifact_sha256"]
        menu = checkpoint(
            root,
            "menu",
            key,
            lambda: training._menu(packet, spec, original, root / "probes", budget),
        )
        checks = {}
        if menu["kind"] == "response":
            for option in menu["proposals"]:
                name = option["name"]
                print("Check", task, index, name, flush=True)
                checks[name] = checkpoint(
                    root,
                    name,
                    content_hash([key, menu, name]),
                    lambda option=option: _release(
                        packet, original, spec, menu, option, budget
                    ),
                )
        if training._identity() != code:
            raise ValueError("Training source changed")
        return sealed_write(
            root / "summary.json",
            {
                "plan": key,
                "menu": content_hash(menu),
                "reason": menu["reason"],
                "probe_calls": menu.get("search_calls", 0),
                "checks": {
                    k: {
                        "sha256": content_hash(v),
                        "calls": v["calls"],
                        "agreement": v["agreement"],
                    }
                    for k, v in checks.items()
                },
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--task", required=True)
    cli.add_argument("--index", type=int, required=True)
    args = cli.parse_args()
    print(run(args.source, args.root, args.task, args.index))
