"""Run exactly the public protected equation revision on recovered first graphs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.orion_unified import api
from scripts.phase_c_run import evidence
from scripts.protected_rehearsal import connected, predict, shapes
from scripts.protected_rehearsal import run as protocol

from . import early, replay, screen, worker

PLAN = ids.PROJECT / "docs/PHASE_C_LATENT_REVISION_CHECK.md"


def sources():
    return {
        "protocol": ids.sha(PLAN),
        "code": ids.sha(Path(__file__)),
        "revision": connected.identity(),
        "adapter": api._loaded(),
        "recovery": replay.sources(),
    }


def record(choice, public, rows):
    """Use the published equation adapter, with a new experimental provenance."""
    model = choice["model"]
    method = "refined_checkpoint" if "/raw" in choice["terminal"] else "saved_fit"
    layout = {
        name: sorted(channels)
        for name, channels in inputs(rows[0]).items()
        if name != "time"
    }
    domains = model["domains"]
    info = api._describe(method, model, layout)
    api._schema(layout, domains, info)
    p = locks.plain(
        {
            "protocol": api.VERSION,
            "implementation": api._loaded(),
            "method": method,
            "origin": {
                "public": public,
                "checkpoint": content_hash(choice),
                "experiment": "signed-memory-recovery",
            },
            "numerical_only": True,
            "layout": layout,
            "domains": domains,
            "model": model,
            "measured_starts": api._starts(method, model, layout),
            **info,
        }
    )
    result = p | {ids.DIGEST: content_hash(p)}
    api._check(result)
    return result


def decide(path: Path, rec: dict, proof: dict, rows: list, key: str):
    """The same search sees each distinct starting equation, regardless of policy."""
    folder = path / "attempts"
    folder.mkdir(parents=True, exist_ok=True)
    events = [inputs(row) for row in rows]
    expected = api.predict(rec, events)
    study = shapes.Study.make(rec, rows, expected)
    result = connected.select(study, proof, folder, key)
    final = result["result"]
    summary = {
        "receipt": protocol.receipts(folder),
        "record": rec,
        "proof": proof,
        "scales": study.scales,
        "reason": result.get("reason"),
        "rule": None,
    }
    if final:
        rule = final["rule"]
        team, _ = predict.bind(rec, rule, proof, events)
        law = numeric.bundle(team, rule["model"])
        curve = numeric.Engine(law, rule["parts"])()
        directions = screen.existing(rec, law, curve, events)
        summary.update(
            rule=rule,
            effort=final["effort"],
            metrics=final["metrics"],
            roles=directions,
            graph=final["graph"],
            equations=final["equations"],
            recovery=final["recovery"]["focus"],
        )
    return summary


def check(path: Path, label: str, ref: str):
    item = ids.read(path / label / "decision.json", ref)["value"]
    if protocol.receipts(path / label / "attempts") != item["receipt"]:
        raise ValueError("Revision attempts changed")
    return item


def included(proposal: dict | None, result: dict) -> bool:
    """A submitted label is insufficient. Require both edges and the nominated sign."""
    if not result.get("rule") or not proposal:
        return False
    driver, target, sign = proposal["offer"]["link"]
    alias = result["record"]["equations"]["symbols"].get(proposal["state"])
    return any(
        (r["driver"], r["target"], r["state"], r["sign"])
        == (driver, target, alias, sign)
        for r in result["roles"]
    )


def one(root: Path, name: str, first: dict, recovered: dict, pin: str):
    text, rows = release.packet(design.ROOT / "compiled" / name)
    public = content_hash([text, rows])
    if public != first["public"]:
        raise ValueError("Changed public text or training rows")
    proof = evidence.constraints(text, rows)
    bank = ids.read(root / "early" / name / "bank.json", first["bank"])["value"]
    path = root / "chain" / name
    mapping = {}
    with _lock(path):
        for arm, (source, ref) in recovered.items():
            prior = ids.read(root / "recovery" / name / (source + ".json"), ref)[
                "value"
            ]
            if not prior["chosen"]:
                mapping[arm] = None
                continue
            rec = record(prior["chosen"], public, rows)
            label = rec[ids.DIGEST]
            key = content_hash([pin, public, label])
            place = path / label
            place.mkdir(parents=True, exist_ok=True)
            print("Running", name, arm, label[:10], flush=True)
            locks.stage(
                place,
                "decision",
                key,
                lambda place=place, rec=rec, key=key: decide(
                    place, rec, proof, rows, key
                ),
            )
            commit = sealed_read(place / "decision.json")[ids.DIGEST]
            result = check(path, label, commit)
            offer = bank["candidates"].get(source) if prior["addition"] else None
            applied = included(offer, result)
            mapping[arm] = {"checkpoint": label, "receipt": commit, "active": applied}
            print(
                "Finished",
                name,
                arm,
                applied,
                result["reason"],
                result.get("metrics", {}).get("nmse"),
                flush=True,
            )
    return mapping


def learn(root: Path, constructed: str, replayed: str, models: list[str], workers: int):
    method = design.method()
    first = early.read(root / "early", method, constructed, models)
    recovered = replay.read(root / "recovery", method, constructed, replayed, models)
    if first["cases"].keys() != recovered["cases"].keys():
        raise ValueError("Different public inputs")
    dest = root / "chain"
    with _lock(dest):
        profile = "-".join(["archive", "algorithm", *models])
        source = sources()
        pin = ids.write(
            dest / "plan.json", {"implementation": source, "method": method[ids.DIGEST]}
        )[ids.DIGEST]
        results = execute(
            one,
            {
                k: (root, k, c, recovered["cases"][k], pin)
                for k, c in first["cases"].items()
            },
            workers,
        )
        if sources() != source:
            raise ValueError("Changed protected equation selection")
        return ids.write(
            dest / (profile + ".json"),
            {"recovery": replayed, "plan": pin, "cases": results},
        )


def read(
    root: Path, method: dict, replayed: str, commitment: str, models: list[str]
) -> dict:
    profile = "-".join(["archive", "algorithm", *models])
    index = ids.read(root / (profile + ".json"), commitment)
    plan = ids.read(root / "plan.json", index["plan"])
    if (
        plan
        != {
            "implementation": sources(),
            "method": method[ids.DIGEST],
            ids.DIGEST: index["plan"],
        }
        or index["recovery"] != replayed
    ):
        raise ValueError("Different revision or replay policy")
    for name, policies in index["cases"].items():
        if set(policies) != {"archive", "algorithm", *models}:
            raise ValueError("Missing revision control")
        for status in policies.values():
            if status:
                check(root / name, status["checkpoint"], status["receipt"])
    return index


def issue(item: dict, events: list, backup: list):
    """Forecast open-loop, retaining a record of any event that needed fallback."""
    if not item["rule"]:
        return [
            r if "failed" in r else r | {"fallback": True, "failure": item["reason"]}
            for r in backup
        ]
    out = []
    rule, rec = item["rule"], item["record"]
    for event, parent in zip(events, backup, strict=True):
        try:
            team, review = predict.bind(rec, rule, item["proof"], [event])
            (curve,), gap = predict.simulate(rec, team, rule, [event], item["scales"])
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            out.append(
                parent
                if "failed" in parent
                else parent | {"fallback": True, "failure": str(exc)}
            )
        else:
            out.append(
                {
                    "predicted": curve,
                    "design": content_hash(event),
                    "model": content_hash(rule),
                    "fallback": False,
                    "review": review,
                    "gap": gap,
                }
            )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("constructed")
    cli.add_argument("replayed")
    cli.add_argument(
        "--models", nargs="+", default=list(worker.MODELS), choices=list(worker.MODELS)
    )
    cli.add_argument("--workers", type=int, default=1)
    a = cli.parse_args()
    print(learn(a.root, a.constructed, a.replayed, a.models, a.workers)[ids.DIGEST])
