"""Build one nested training-only parent pool, keeping unfit repairs separate."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    common_construction,
    common_input_revision,
    discovery_checks,
    fitting_input_support,
    integrated_roster,
    isolated_store,
    joint_construction,
    revision_rehearsal,
)
from autoformalism.staged_topology import content_hash
from scripts import audit_parent_breadth as audit
from scripts import run_integrated_training as engine
from scripts import run_joint_rehearsal as joint


def _gaps(plan: dict, spec: dict, train: list[dict]) -> dict:
    """Check the public mechanism and every inferred endpoint independently."""
    support = fitting_input_support.analyze_support(plan["original"], spec, train)
    return {
        "missing_inputs": support["missing_inputs"],
        "missing_paths": support["missing"],
        "missing_effects": revision_rehearsal.conflicts(plan, spec["graph"]["sources"]),
    }


def _preflight(contract: dict, spec: dict, train: list[dict]) -> dict:
    """Pointwise exclusion alone does not preclude the mean objective."""
    if contract["mode"] == "isolated":
        reasons = isolated_store.checks(contract, spec, None, train)
        (t,) = contract["targets"]
        sd = max(1e-8, float(np.std(np.concatenate([r["targets"][t] for r in train]))))
        history = discovery_checks._histories(spec["graph"], train, {t: sd})
        pointwise = history["pointwise_conflict"]
    else:
        result = common_construction.preflight(contract, spec, train)
        reasons = result["reasons"]
        history = result.get("histories", {})
        pointwise = result.get("strict_pointwise_excluded")
    lower = history.get("post_initial_nmse_lower_bound")
    return {
        "reasons": reasons,
        "mean_lower_bound": lower,
        "mean_excluded": lower is not None and lower > discovery_checks.MEAN_LIMIT,
        "pointwise_excluded": pointwise,
    }


def _route(plan: dict, spec: dict, train: list[dict], blockers: dict) -> dict:
    """Offer at most one solver entry. An unsupported edit stays pending."""
    contract = plan["original"]
    gaps = _gaps(plan, spec, train)
    row = gaps | {"variants": []}
    if forbidden := integrated_roster.forbidden_uses(contract, spec):
        return row | {"screen": "impossible", "forbidden": forbidden}
    if blockers:
        return row | {"screen": "insufficient_input_evidence"}
    if not any(gaps.values()):
        check = _preflight(plan["revised"], spec, train)
        row["preflight"] = check
        if check["mean_excluded"]:
            return row | {"screen": "impossible"}
        if check["reasons"]:
            return row | {"screen": "repair_pending"}
        return row | {
            "screen": "eligible",
            "variants": [{"name": "original", "spec": spec}],
        }
    row["screen"] = "repair_pending"
    if contract.get("balance") or contract["mode"] == "isolated":
        return row | {"reason": "requires balance-preserving edit"}
    if not gaps["missing_inputs"] and not gaps["missing_paths"]:
        return row | {"reason": "requires a new response path"}
    finding = common_input_revision.nominate(spec, train)
    if not finding["candidates"]:
        return row | {"reason": finding["reason"]}
    # The signal nominates a hypothesis only. Recheck all obligations, even
    # for a nested edit with zero initial gain. Do no optimizer work here.
    for child in finding["candidates"]:
        if integrated_roster.forbidden_uses(contract, child):
            continue
        if any(_gaps(plan, child, train).values()):
            continue
        check = _preflight(plan["revised"], child, train)
        if check["mean_excluded"] or check["reasons"]:
            continue
        return row | {
            "screen": "repairable",
            "preflight": check,
            "variants": [{"name": child["revision"]["form"], "spec": child}],
            "repair": {
                k: finding[k] for k in ("driver", "target", "equation", "pairs")
            },
        }
    return row | {"reason": "no proposed edit clears structural checks"}


def _order(rows: list[dict], protected: int) -> list[dict]:
    """Preserve the old prefix. Give new graphs and repair routes an early turn."""
    pool = rows[:protected]
    remaining = rows[protected:]
    while remaining:
        screens = {r["screen"] for r in pool}
        graphs = {r["graph"] for r in pool}
        selected = min(
            remaining,
            key=lambda r: (
                r["screen"] != "repairable" or "repairable" in screens,
                r["graph"] in graphs,
            ),
        )
        pool.append(selected)
        remaining.remove(selected)
    return pool


def _pool(
    plan: dict, train: list[dict], blockers: dict
) -> tuple[list[dict], list[str]]:
    """Generate the two-parent reference and a single wide candidate set."""
    first, last = audit.WIDTHS[0], audit.WIDTHS[-1]
    rows, previous, seen = [], [], set()
    for width in (first, last):
        batch = joint_construction.generate(plan, train, width)
        if len(batch["candidates"]) > width:
            raise ValueError("Unexpected number of parents")
        entries = zip(batch["candidates"], batch["provenance"], strict=True)
        for index, (spec, meta) in enumerate(entries, 1):
            ids = audit._identify(spec)
            if ids["exact"] != meta["spec_sha256"]:
                raise ValueError("Constructor changed parent identity")
            if width == first:
                previous.append(ids["exact"])
            if ids["structure"] in seen or len(rows) >= last:
                continue
            seen.add(ids["structure"])
            rows.append(
                ids
                | {
                    "spec": spec,
                    "origin": meta["origin"],
                    "generated_width": width,
                    "generated_index": index,
                }
                | _route(plan, spec, train, blockers)
            )
    if [r["exact"] for r in rows[: len(previous)]] != previous:
        raise ValueError("Could not preserve distinct registered parents")
    return _order(rows, len(previous)), previous


def prepare(task: str, omitted: list[str]) -> dict:
    """Read only the fitting subset and preserve the guarded joint intake."""
    return prepare_subset(*engine._input(task, omitted))


def prepare_subset(text: str, train: list[dict], data: dict) -> dict:
    """Build the same roster when a locked reader supplies just the fitting events."""
    read = engine.prose_reader.incumbent(text, train)
    if read is None:
        raise ValueError("Unsupported task interpretation")
    reader, contract = read
    screen = engine.integrated_specification.assess(contract, train)
    if screen["status"] == "conflict":
        raise ValueError("Conflicting public specification")
    if screen["initialization"] not in engine.specification_revision.SHARED:
        raise ValueError("Unsupported preparation")
    if any(
        contract.get("target_domains", {}).get(t) not in ("positive", "nonnegative")
        for t in contract["targets"]
    ):
        raise ValueError("Unsupported target domain")
    plan = joint_construction.requests(contract, train, screen)
    blockers = engine.fit_contrasts.opportunities(contract, train)["blockers"]
    pool, previous = _pool(plan, train, blockers)
    return {
        "contract": contract,
        "reader": reader,
        "train": train,
        "data": data,
        "guarded": True,
        "responses": plan,
        "blockers": blockers,
        "previous": previous,
        "shortfall": audit.WIDTHS[-1] - len(pool),
        "pool": pool,
    }


def _archived(source: Path, data: dict) -> list[str] | None:
    """Read only this subset's registered proposal identities, never its fits."""
    plan = sealed_read(source / "plan.json")
    intake = sealed_read(source / "intake.json")
    policy = plan["policy"]
    if (
        plan["input"] != data
        or intake["plan"] != plan["artifact_sha256"]
        or policy["max_parents"] != audit.WIDTHS[0]
        or not (
            policy["training_only"] and policy.get("joint") and policy.get("guarded")
        )
    ):
        raise ValueError("Unrelated archived intake")
    path = source / "roster.json"
    if not path.exists():
        return None
    saved = sealed_read(path)
    if saved["upstream"] != intake["artifact_sha256"]:
        raise ValueError("Unrelated archived roster")
    return [content_hash(s) for s in saved["result"]["candidates"]]


def _summarize(task: str, data: dict, previous: list[str] | None) -> dict:
    """Measure generation once and keep compact receipts without training rows."""
    start = perf_counter()
    packet = prepare(task, data["omitted"])
    pool = packet["pool"]
    expected = None if packet["blockers"] else packet["previous"]
    if data != packet["data"] or previous != expected:
        raise ValueError("Could not reproduce the registered fitting subset or parents")
    return {
        "seconds": perf_counter() - start,
        "pool_sha256": content_hash(pool),
        "registered": previous,
        "blockers": packet["blockers"],
        "shortfall": packet["shortfall"],
        "widths": {
            str(n): {
                "unique": audit._unique(pool[:n]),
                "screen": dict(Counter(r["screen"] for r in pool[:n])),
            }
            for n in audit.WIDTHS
        },
    }


def run(root: Path, source: Path) -> dict:
    """Audit every complement against an immutable guarded proposal archive."""
    if root.resolve().is_relative_to(source.resolve()):
        raise ValueError("Use a separate output directory")
    with _lock(root):
        plan = sealed_write(
            root / "plan.json",
            {
                "protocol": "parent-breadth-pool-1",
                "training_only": True,
                "inputs": joint.plan(guarded=True),
                "scripts": {
                    p.name: content_hash(p.read_text())
                    for p in (Path(__file__), Path(audit.__file__))
                },
            },
        )
        pin = plan["artifact_sha256"]
        cases = {}
        for task, entry in plan["inputs"]["cases"].items():
            for fold, omitted in entry["splits"].items():
                _, _, data = engine._input(task, omitted)
                previous = _archived(source / task / fold, data)
                key = f"{task}/{fold}"
                cases[key] = engine.storage.checkpoint(
                    root,
                    key,
                    content_hash([pin, key, data, previous]),
                    partial(_summarize, task, data, previous),
                )
                print(key, cases[key]["widths"]["24"]["screen"], flush=True)
        return sealed_write(root / "summary.json", {"plan": pin, "cases": cases})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.root, args.source)["artifact_sha256"])
