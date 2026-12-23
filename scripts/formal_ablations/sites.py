"""Reconstruct both primary expansion decisions, then seal anonymous 20B requests."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts.coupled_revision import dispatch, placement, records, suggest, trial
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.interaction_evidence import stage
from scripts.protected_rehearsal import frontier, policy, run

from . import design


def anchors(folder: Path, prefix: dict) -> tuple[dict, dict]:
    """Second screen follows the best admitted *first round* candidate, when any."""
    pool = frontier.recover(folder, prefix)
    refit = prefix["stages"]["refit"]
    first = [c for c in pool if c["id"].startswith("expand0-")]
    return refit, min(first, key=policy.error) if first else refit


def locate(study, grid: dict, current: dict):
    """Recover the location without consuming a suggestion or future outcomes."""
    model = current["model"]
    flags = current["review"]["report"]["repeated"]
    profile = placement.profile(
        study.team, model, grid["fit"], study.rows, study.sd, flags
    )
    site, why = placement.select(study.team, model, grid["fit"], profile, flags)
    return site, why, profile.refit


def packet(study, site, earlier: list, current: dict) -> dict:
    """Use the frozen request format, including the earlier attempted operations."""
    mode = study.team.law.ports[site.port].mode
    return suggest.packet(site, mode, earlier, current["review"]["report"]["repeated"])


def _extract(root: Path, name: str, info: dict, folder: Path, record: dict) -> dict:
    if not record["result"]:
        return {"sites": [], "reason": record["reason"]}
    _, _, _, study = run.case(root / "run", root / "compiled", name, info["ref"])
    prefix = record["prefix"]
    earlier, slots = [], []
    for i, inc in enumerate(anchors(folder, prefix)):
        label = f"expand{i}"
        path = folder / (label + "-ranking.json")
        ranking = sealed_read(path)
        if ranking["artifact_sha256"] != record["receipts"][path.stem]:
            raise ValueError("Unbound original location")
        expected = ranking["value"]
        spot, why, coefficients = locate(study, prefix["grid"], inc)
        records.same(why, expected["activation"], "Changed site")
        records.same(coefficients, expected["refit"], "Changed refitting direction")
        records.same(why, prefix["profiles"][label]["activation"], "Unbound evidence")
        slots.append(
            {
                "round": i,
                "anchor": content_hash(inc),
                "screen": ranking["artifact_sha256"],
                "ask": why["ask"],
                "earlier": earlier,
                "packet": packet(study, spot, earlier, inc) if spot else None,
            }
        )
        earlier = [c["term"] for c in expected["bank"]]
    return {"sites": slots}


def _one(root: Path, dest: Path, name: str, info: dict, pin: str) -> dict:
    folder, item, _ = design.case(root, name, info)
    out = dest / "evidence" / info["ref"]["public"]
    with _lock(out):
        return trial.save(
            out,
            "sites",
            content_hash([pin, info, item["artifact_sha256"]]),
            lambda: _extract(root, name, info, folder, item),
        )


def index(entries: dict) -> tuple[dict, dict]:
    tasks, packets = {}, {}
    for name, result in sorted(entries.items()):
        for row in result["sites"]:
            if row["packet"] is None:
                continue
            label = f"e{len(tasks):02}"
            packets[label] = row["packet"]
            tasks[label] = {
                "label": label,
                "name": name,
                "round": row["round"],
                "ask": row["ask"],
                "anchor": row["anchor"],
                "screen": row["screen"],
                "packet": content_hash(row["packet"]),
            }
    return tasks, packets


def prepare(root: Path, dest: Path, workers: int) -> dict:
    """Share a call only for byte-identical requests built from training evidence."""
    method = design.method()
    roster = design.roster(root, method)
    cfg = design.experiment(method, "single-site-comparison")
    with _lock(dest):
        pin = locks.pin(dest, cfg, design.sources("sites"))
        jobs = {k: (root, dest, k, v, pin) for k, v in roster.items()}
        entries = execute(_one, jobs, workers)
        tasks, packets = index(entries)
        if not packets:
            return sealed_write(dest / "no_sites.json", {"plan": pin, "tasks": entries})
        batch = stage.pin_batch(dest, pin, tasks, packets)
        sealed_write(
            dest / "prepare.json",
            {
                "plan": pin,
                "batch": batch["artifact_sha256"],
                "entries": content_hash(entries),
            },
        )
        return dispatch.compact(dest)


def cached(dest: Path, others: list[Path]) -> dict:
    """Check the precise provider payload, worker and model revision before reuse."""
    plan = api._load(dest / "dispatch/20b")
    found = {}
    for other in others:
        earlier = api._load(other)
        if any(
            plan[k] != earlier[k] for k in ("worker_sha256", "revision", "protocol")
        ):
            continue
        ready = api.responses(other)
        by_body = {api._ordered_hash(earlier["requests"][k]): k for k in ready}
        for label, req in plan["requests"].items():
            if api._ordered_hash(req) in by_body:
                found[label] = (str(other), by_body[api._ordered_hash(req)])
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=design.ROOT)
    parser.add_argument("--dest", type=Path, default=design.OUTPUT / "prompts")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache", type=Path, action="append", default=[])
    args = parser.parse_args()
    result = prepare(args.root, args.dest, args.workers)
    if "aliases" not in result:
        print("No placements available")
        return
    print(
        {
            "logical": len(result["aliases"]),
            "physical": len(set(result["aliases"].values())),
            "worker": result["worker"],
            "cached": cached(args.dest, args.cache),
        }
    )


if __name__ == "__main__":
    main()
