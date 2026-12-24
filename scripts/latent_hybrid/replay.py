"""Recover numerical forecasts from unchanged initial fits, keeping any warnings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import graph, history, recover
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.orion_signed import joint

from . import early, initial, worker

PLAN = ids.PROJECT / "docs/PHASE_C_LATENT_REPLAY_CHECK.md"


def sources():
    return {
        "protocol": ids.sha(PLAN),
        "files": {
            p.name: ids.sha(p)
            for p in [Path(m.__file__) for m in (graph, history, recover)]
            + [Path(__file__)]
        },
    }


def saved(
    path: Path,
    engine: str,
    receipt: str,
    text: str,
    rows: list,
    bank: dict,
    k: str | None,
):
    """Bind each diagnostic to the two candidates and optimizer logs."""
    choice = ids.read(path / "choice.json", receipt)
    plan = ids.read(path / "plan.json", choice["plan"])
    _, c = joint.prose_reader.incumbent(text, rows)
    expected = initial.compile_roster(bank, k)
    signed = engine == "signed"
    specs, root = graph.roster(path, signed, c)
    if (
        engine != release.route(text, rows)
        or not choice["training_only"]
        or sealed_read(root / "roster.json")["result"] != expected
    ):
        raise ValueError("Different solver, public graph roster or training scope")
    if not signed:
        if plan["fold_sha256"] != content_hash(rows) or plan[
            "prompt_sha256"
        ] != content_hash(text):
            raise ValueError("Different optimizer data")
        return choice, c, history._protected(root, choice, plan, specs, rows)
    intake = sealed_read(root / "intake.json")
    request = joint.joint_construction.requests(c, rows, intake["screen"])
    roster = sealed_read(root / "roster.json")
    if (
        plan["public"] != content_hash([text, rows])
        or intake["plan"] != choice["plan"]
        or roster["upstream"] != content_hash([choice["plan"], request])
    ):
        raise ValueError("Different optimizer inputs")
    seq = []
    for i, (spec, ledger) in enumerate(zip(specs, choice["candidates"], strict=True)):
        label = f"p{i:02d}"
        key = content_hash([choice["plan"], request, roster["result"], label])
        seq.append((spec, history.signed_stages(root, label, ledger, key)))
    return choice, c, seq


def select(
    path: Path,
    engine: str,
    receipt: str,
    text: str,
    rows: list,
    bank: dict,
    k: str | None,
):
    """Use existing post-fit endpoint checks, numerical grids and forecast ranking."""
    choice, c, parents = saved(path, engine, receipt, text, rows, bank, k)
    scales = {
        n: max(float(np.std(np.concatenate([r["targets"][n] for r in rows]))), 1e-8)
        for n in sorted(c["targets"])
    }
    finals, raw, review, trials = [], [], [], []
    for i, (spec, stages) in enumerate(parents):
        for stage, record in stages:
            source = f"p{i:02d}/{stage}"
            good, other = graph.endpoints(c, spec, rows, record)
            trials.append(
                {
                    "source": source,
                    "agreement": record["numerical_agreement"],
                    "reasons": record["decision"]["reasons"],
                    "nmse": record["nmse"],
                }
            )
            for dest, values, tag in ((finals, good, "terminal"), (raw, other, "raw")):
                for j, (parameters, steps) in enumerate(values):
                    m = {
                        "spec": spec,
                        "parameters": parameters,
                        "steps": steps,
                        "scales": scales,
                        "domains": c["target_domains"],
                    }
                    dest.append((f"{source}/{tag}{j}", m))
    chosen = recover._score(finals, rows, review) or recover._score(raw, rows, review)
    addition = None
    if k and chosen and chosen["terminal"].startswith("p01/"):
        model = chosen["model"]
        r = model["spec"]["revision"]
        decay, gain = r["free"]
        g = model["parameters"][gain]
        addition = {
            "gain_abs": abs(g),
            "log_rate": model["parameters"][decay],
            "active": abs(g) > 0,
        }
    return {
        "terminal": chosen["terminal"] if chosen else None,
        "receipt": receipt,
        "reason": choice["reason"],
        "original": choice["route"],
        "trials": trials,
        "review": review,
        "chosen": chosen,
        "addition": addition,
    }


def one(root: Path, name: str, first: dict, pin: str) -> dict:
    path = root / "recovery" / name
    text, rows = release.packet(design.ROOT / "compiled" / name)
    if content_hash([text, rows]) != first["public"]:
        raise ValueError("Different training request")
    directory = root / "early" / name
    bank = ids.read(directory / "bank.json", first["bank"])["value"]
    base = (
        design.ROOT
        / "run/construction/cohort/fits"
        / first["public"]
        / "panel/base/study/basis/public/fit/base/first"
    )
    original = sealed_read(base / "export.json")
    if original["public"] != first["public"] or not release._verified(
        original["choice"]
    ):
        raise ValueError("Wrong archived optimizer")
    selections = {
        "archive": (
            base / original["engine"] / "fit",
            original["engine"],
            original["choice"]["fit_receipt"],
            None,
        )
    }
    for a, v in first["arms"].items():
        k = v["key"]
        label = k or "ordinary"
        info = first["data"][label]
        selections[a] = (directory / label, info["engine"], info["receipt"], k)
    labels = {}
    with _lock(path):
        for arm, (folder, engine, receipt, choice) in selections.items():
            label = choice or ("base" if arm == "archive" else "ordinary")
            key = content_hash(
                [pin, first["public"], receipt, engine, label, first["bank"]]
            )

            def replay(folder=folder, engine=engine, receipt=receipt, choice=choice):
                return select(folder, engine, receipt, text, rows, bank, choice)

            record = locks.stage(path, label, key, replay)
            labels[arm] = [label, content_hash({"plan": key, "value": record})]
            print(name, arm, record["terminal"], record["addition"], flush=True)
    return labels


def run(root: Path, constructed: str, models: list[str], workers: int):
    method = design.method()
    cases = early.read(root / "early", method, constructed, models)["cases"]
    dest = root / "recovery"
    with _lock(dest):
        profile = "-".join(["archive", "algorithm", *models])
        source = sources()
        pin = ids.write(
            dest / "plan.json", {"implementation": source, "method": method[ids.DIGEST]}
        )[ids.DIGEST]
        results = execute(
            one, {k: (root, k, c, pin) for k, c in cases.items()}, workers
        )
        if sources() != source:
            raise ValueError("Changed numerical replay implementation")
        return ids.write(
            dest / (profile + ".json"),
            {"initial": constructed, "plan": pin, "cases": results},
        )


def read(
    root: Path, method: dict, constructed: str, commitment: str, models: list[str]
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
        or index["initial"] != constructed
    ):
        raise ValueError("Different recovery or initial choices")
    for name, policies in index["cases"].items():
        if set(policies) != {"archive", "algorithm", *models}:
            raise ValueError("Missing recovery control")
        for label, receipt in policies.values():
            ids.read(root / name / (label + ".json"), receipt)
    return index


def predict(choice: dict, batch: list) -> list:
    """Retain diagnostic only. Never issue a sample outside the public domain."""
    if not choice:
        return []
    model = choice["model"]
    out = []
    for e in batch:
        identity = content_hash(e)
        try:
            curve, check = graph.predict(model, e)
            if graph.domain_issues([curve], model["domains"]):
                raise ArithmeticError("output_domain_violation")
        except ArithmeticError as exc:
            out.append({"design": identity, "failed": str(exc) or "forecast failed"})
        else:
            out.append(
                {
                    "predicted": curve,
                    "design": identity,
                    "fallback": False,
                    "method": "checkpoint_replay",
                    "review": {
                        "paths": "unconfirmed",
                        "scientific_conclusion": "unresolved",
                    },
                    "model": content_hash(model),
                    "numerics": check,
                }
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("constructed")
    p.add_argument(
        "--models", nargs="+", default=list(worker.MODELS), choices=list(worker.MODELS)
    )
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(run(a.root, a.constructed, a.models, a.workers)[ids.DIGEST])
