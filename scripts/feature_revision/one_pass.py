"""Run the supported feature repair alone and verify the extracted model archive."""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import labels, protocol, trial
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import blind, connected, detached, run, search, shapes

from . import cohort, delivery, depth, experiment, features

PLAN = Path("docs/PHASE_C_FEATURE_LAST_PASS.md")


class Ordered(shapes.Study):
    """Give the optimizer identical constraint order under renaming of roles."""

    @classmethod
    def of(cls, study):
        return cls(**{f.name: getattr(study, f.name) for f in fields(shapes.Study)})

    def ordered(self, record: dict) -> dict:
        contrast = record["contrasts"]
        indices = {r["trajectory_id"]: i for i, r in enumerate(self.rows)}
        names = self.team.law.targets
        columns = {k: i for i, k in enumerate(names)}
        if len(indices) != len(self.rows) or len(columns) != len(names):
            raise ValueError("Ambiguous event or target")

        def key(p):
            return indices[p["on"]], indices[p["off"]], columns[p["target"]], p["start"]

        pairs = sorted(contrast["pairs"], key=key)
        return record | {"contrasts": contrast | {"pairs": pairs}}

    def report(self, model, curve):
        return self.ordered(super().report(model, curve))


def _choose(local, proof, parent, refs, coarse, grid, folder, key):
    """Skip all fits and sensitivity calculations when misses are isolated."""
    groups = features.groups(refs[-1])
    n = sum(g["misses"] >= 2 for g in groups)
    if not n:
        return None, None, {"groups": 0, "fits": 0, "calls": 0}
    study = Ordered.of(local)
    rank, slots, decisions = experiment.evaluate(
        search.Search(study, folder, key, grid),
        proof,
        parent,
        [study.ordered(r) for r in refs],
        study.ordered(coarse),
        [depth.SOURCE],
    )
    decision = decisions[depth.SOURCE]
    if (
        list(slots) != decision["slots"]
        or len(slots) > 3 * n
        or decision["work"]["calls"] > len(slots) * trial.LIMIT
        or any(rank["groups"][i]["misses"] < 2 for i in range(n))
    ):
        raise ValueError("Unaccounted work or nonrecurring group")
    effort = {
        "groups": n,
        "fits": len(slots),
        "slots": decision["slots"],
        "screen": rank["cost"],
        **decision["work"],
    }
    return decision["selected"], rank, effort


def _accept(mode, check):
    """A structural gain needs evidence outside the best single schedule."""
    return mode == "refit" or all(check[k]["supported"] for k in ("fine", "check"))


def _revision(study, proof, saved, anchors, folder, key, rename):
    if study is None:
        return {"result": None, "reason": "unavailable_equation_adapter"}
    grid = saved["prefix"]["grid"]
    args = study, proof, saved, anchors
    base, local, rules, start, refs, coarse = experiment.restore(*args, rename)
    pick, rank, effort = _choose(local, rules, start, refs, coarse, grid, folder, key)
    result = saved["result"]
    outcome = "no_recurrence" if not effort["groups"] else "retain"
    review = {}
    if pick:
        if rename:
            # Restore public labels only after optimization and ranking have ended.
            _, _, mapping = blind.anonymize(study, proof)
            if len(set(mapping.values())) != len(mapping):
                raise ValueError("Ambiguous inverse mapping")
            inv = {v: k for k, v in mapping.items()}
            pick = pick | {"rule": experiment._rename(pick["rule"], inv)}
            base, _, rules, start, refs, coarse = experiment.restore(*args, False)
        cohort._check_cost(start, pick["rule"], pick["mode"])
        # Re-evaluate all commitments in their *original* order, also for aliases.
        candidate = experiment._inspect(
            base, rules, pick, refs, coarse, grid, rank, False
        )
        _, _, check = depth._screen(
            experiment._bind(base, rules, pick["rule"]), grid, candidate, refs, coarse
        )
        review = {"change": pick["mode"], "gains": pick["gains"], "deletion": check}
        if _accept(pick["mode"], check):
            result = candidate
            outcome = pick["mode"]
        else:
            outcome = "single_event_dependent"
    return {
        "result": {
            "report": result["report"],
            "rule": result["rule"],
            "graph": result["graph"],
            "equations": result["equations"],
            "effort": effort,
            "recovery": {"outcome": outcome, **review},
        }
    }


def _task(root, public, dest, name, ref, before, pin, rename):
    spec = before["tasks"][name]
    saved, _, proof, study, anchors = experiment.baseline(
        root, public, name, ref, before["plan"], spec
    )
    folder, key = protocol.assignment(dest, pin, ref)
    with _lock(folder):
        if not (folder / "decision.json").exists():
            data = _revision(study, proof, saved, anchors, folder, key, rename)
            sealed_write(
                folder / "decision.json",
                locks.plain(
                    {
                        "key": key,
                        "source": saved["artifact_sha256"],
                        "receipts": run.receipts(folder),
                        **data,
                    }
                ),
            )
        record = run.check_folder(folder, key)
        if record["source"] != saved["artifact_sha256"]:
            raise ValueError("Different connected model")
        payload = record["result"] or {"rule": None, "graph": saved["original_graph"]}
        decision = delivery._materialize(
            dest, root / "connected", spec, payload, record["artifact_sha256"]
        )
    print(name, payload.get("recovery", {}).get("outcome", "unchanged"), flush=True)
    return decision


def identity():
    return {
        "driver": detached._digest(Path(__file__)),
        "plan": detached._digest(PLAN),
        "fit": depth.identity(),
        "aliases": detached._digest(Path(labels.__file__)),
        "bundle": detached._digest(Path(delivery.__file__)),
    }


def run_one(root: Path, public: Path, dest: Path, workers: int, rename: bool):
    """Resume the connected model, fit one pass only and replay every schedule."""
    if workers < 1:
        raise ValueError("Expected positive workers")
    cold.separate(dest, [root, public])
    if not (root / "connected/verified.json").exists():
        connected.rehearse(root, public, workers)
    refs, before, origin = experiment.inputs_for(root, public)
    cohort.validate_packets(public, refs)
    with _lock(dest):
        code = identity()
        pin = locks.pin(dest, {"connected": origin, "rename": rename}, code)
        jobs = {
            k: (root, public, dest, k, ref, before, pin, rename)
            for k, ref in refs.items()
        }
        roster = execute(_task, jobs, workers)
        manifest = sealed_write(dest / "manifest.json", {"plan": pin, "tasks": roster})
        observed = connected._forecast(root, dest, public, pin, refs, manifest, workers)
        cohort.validate_packets(public, refs)
        if (
            code != identity()
            or sealed_read(root / "connected/verified.json")["artifact_sha256"]
            != origin
            or content_hash(before["tasks"])
            != content_hash(sealed_read(root / "connected/manifest.json")["tasks"])
        ):
            raise ValueError("Changed implementation or source models")
        return sealed_write(dest / "verified.json", observed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "dest"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--rename", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    summary = run_one(**vars(cli.parse_args()))
    print({k: summary[k] for k in ("models", "events", "mean", "archive")})
