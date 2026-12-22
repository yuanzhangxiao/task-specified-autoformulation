"""Launch or verify a protected feature experiment against all current packets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import labels, protocol, records
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import detached, policy, run
from scripts.shape_screen import assemble

from . import experiment, features, fit, select


def validate_packets(public: Path, refs: dict) -> None:
    """Check the packet contents even when every worker has a cached decision."""
    if not refs or {x.name for x in public.iterdir() if x.is_dir()} != set(refs):
        raise ValueError("Wrong packet roster")
    for name, ref in refs.items():
        _, rows = assemble.read_public(public / name, ref["public"])
        if len(rows) != ref["count"]:
            raise ValueError("Changed training count")


def boundary(public: Path, refs: dict, source: str, compare: bool, rename: bool):
    validate_packets(public, refs)
    return {
        "config": experiment.config(source, compare, rename),
        "inputs": {k: r["public"] for k, r in refs.items()},
        "labels": detached._digest(Path(labels.__file__)),
        "driver": experiment.identity(),
    }


def launch(root, public, dest, workers, compare=False, rename=False):
    """Recheck caches and pin the code that reverses lexical order before fitting."""
    cold.separate(dest, [root, public])
    refs, _, source = experiment.inputs_for(root, public)
    contract = boundary(public, refs, source, compare, rename)
    with _lock(dest):
        sealed_write(dest / "boundary.json", contract)
    result = experiment.run_all(
        root, public, dest, workers, compare=compare, rename=rename
    )
    if contract != boundary(public, refs, source, compare, rename):
        raise ValueError("Boundary changed during execution")
    return result


@dataclass(frozen=True)
class Panel:
    root: Path
    public: Path
    dest: Path
    refs: dict
    prior: dict
    ledger: dict
    compare: bool
    rename: bool


def read(root: Path, public: Path, dest: Path, compare=True, rename=False) -> Panel:
    """Require complete sealed decisions and the identical construction snapshot."""
    refs, prior, source = experiment.inputs_for(root, public)
    expected = boundary(public, refs, source, compare, rename)
    if sealed_read(dest / "boundary.json")["artifact_sha256"] != content_hash(expected):
        raise ValueError("Training or role mapping changed")
    pin = cold.check_plan(dest, expected["config"], expected["driver"])
    ledger = sealed_read(dest / "manifest.json")
    if ledger["plan"] != pin or ledger["tasks"].keys() != refs.keys():
        raise ValueError("Incomplete feature panel")
    return Panel(root, public, dest, refs, prior, ledger, compare, rename)


def _check_cost(original: dict, result: dict, mode: str):
    """Relate counted simplicity to the actual fitted parameter/state dimensions."""
    a, b = [policy.cost(row) for row in (original, result)]
    delta = tuple(y - x for x, y in zip(a, b, strict=True))
    points = len(result["model"]["point"]) - len(original["model"]["point"])
    kind = (result["route"] or {}).get("kind")
    lag = int(mode == "route" and kind == "lag")
    addition = int(mode != "refit")
    old, new = original["model"]["terms"], result["model"]["terms"]
    if (
        delta[0] != lag
        or delta[2] != addition
        or points != addition + lag
        or (mode != "route" and result["route"] != original["route"])
        or (mode == "route" and (original["route"] or kind not in ("direct", "lag")))
        or (mode == "refit" and old != new)
        or (mode == "term" and old != new[:-1])
        or (mode == "route" and len(old) != len(new))
    ):
        raise ValueError("Changed structural budget")


def replay(
    decision: dict,
    ranking: dict,
    slots: dict,
    parent: dict,
    compare: bool,
    renamed: bool,
):
    """Recompute the policies and their actual charges from saved candidate audits."""
    groups = ranking["groups"]
    prior = parent["report"]
    evidence = features.groups(prior)
    observed = [
        {k: group[k] for k in ("kind", "output", "misses", "applicable", "focus")}
        for group in groups
    ]
    records.same(evidence, observed, "Changed trigger")
    names = list(select.POLICIES) if compare else [select.PRIMARY]
    needed = set()

    def fetch(i, mode, objective):
        tag = select.tag(i, mode, objective)
        needed.add(tag)
        return slots[tag]

    outcomes = {k: select.decide(groups, fetch, prior["nmse"], k) for k in names}
    records.same(outcomes, decision["decisions"], "Changed policy")
    if compare:
        for i, g in enumerate(groups):
            for mode in fit.MODES:
                if mode == "refit" or mode in g:
                    fetch(i, mode, "shape")
        for batch in select.batches(groups, select.POLICIES[select.PRIMARY]):
            for i, mode, _ in batch:
                a, b = (fetch(i, mode, o) for o in fit.OBJECTIVES)
                if (a["coords"], a["steps"]) != (b["coords"], b["steps"]):
                    raise ValueError("Incomparable coordinate boxes")
    if needed != set(slots) or sorted(needed) != decision["attempts"]:
        raise ValueError("Unaccounted fits")
    for k, s in slots.items():
        if (
            k != s["tag"]
            or len(s["audits"]) > 3
            or not 0 <= s["calls"] <= select.trial.LIMIT
        ):
            raise ValueError("Excess trial")
    chosen = {}
    for row in outcomes.values():
        if (q := row["selected"]) is None:
            continue
        ident = q["rule"]["choice"]
        result = decision["choices"][ident]
        records.same(result["rule"], q["rule"], "Unverified model")
        if q["nmse"] != result["report"]["nmse"] or q["violations"]:
            raise ValueError("Unverified score")
        if not renamed:
            _check_cost(parent["rule"], q["rule"], q["mode"])
            if features.guard(prior, result["report"]):
                raise ValueError("Prior commitment lost")
        chosen[ident] = result
    if chosen.keys() != decision["choices"].keys():
        raise ValueError("Unknown saved model")


def case(panel: Panel, name: str):
    """Return the checked parent, ranking and complete experiment for one task."""
    ref = panel.refs[name]
    spec = panel.prior["tasks"][name]
    base = panel.root / "connected"
    old, old_key = protocol.assignment(base, panel.prior["plan"], ref)
    roster = sealed_read(base / ref["public"] / "selection.json")
    if roster["artifact_sha256"] != spec["selection"]:
        raise ValueError("Different original model")
    anchor = run.check_folder(old, old_key, roster["revision"])
    folder, key = protocol.assignment(panel.dest, panel.ledger["plan"], ref)
    decision = run.check_folder(folder, key, panel.ledger["tasks"][name])
    if (
        decision["public"] != ref["public"]
        or decision["events"] != spec["events"]
        or decision["source"] != anchor["artifact_sha256"]
    ):
        raise ValueError("Different starting fit")
    parent = anchor["result"]
    if parent is None:
        if decision["choices"] or decision["decisions"] or decision["receipts"]:
            raise ValueError("Revision without a source equation")
        return parent, decision, {}, {}
    if set(decision["receipts"]) != {"ranking", *decision["attempts"]}:
        raise ValueError("Incomplete fit history")
    ranking = sealed_read(folder / "ranking.json")["value"]
    slots = {
        k: sealed_read(folder / (k + ".json"))["value"] for k in decision["attempts"]
    }
    replay(decision, ranking, slots, parent, panel.compare, panel.rename)
    return parent, decision, ranking, slots


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "public", "dest"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--rename", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    source = args.root, args.public, args.dest
    if not args.verify_only:
        launch(*source, args.workers, args.compare, args.rename)
    panel = read(*source, args.compare, args.rename)
    n = sum(len(case(panel, name)[3]) for name in panel.refs)
    print(
        panel.ledger["artifact_sha256"],
        len(panel.refs),
        "verified,",
        n,
        "opportunities",
    )


if __name__ == "__main__":
    cli()
