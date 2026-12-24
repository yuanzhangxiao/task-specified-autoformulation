"""Assemble a local, offline review after scoring. No model-selection interfaces."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import requests
from scripts.graph_release import locks
from scripts.protected_rehearsal import predict

from . import (
    ablation,
    audit,
    chain,
    coverage,
    early,
    evaluate,
    explain,
    issue,
    names,
    portfolio,
    probe,
    replay,
    search,
    traces,
    train,
)


def position(index: dict, arm: str):
    return index["metrics"].get(index["arms"][arm])


def band(a: float, b: float) -> str:
    return (
        "within"
        if abs(a - b) <= search.band(a, b)
        else ("better" if a < b else "worse")
    )


def contrast(cases: list[dict], arm: str, base: str, split: str = "val") -> dict:
    """Keep the denominator explicit and never turn a missing comparison into a tie."""
    diffs = []
    labels = []
    pairs = []
    checks = []
    for v in cases:
        panel = v[split]
        a, b = position(panel, arm), position(panel, base)
        if a and b and a["nmse"] is not None and b["nmse"] is not None:
            pairs.append((a["nmse"], b["nmse"]))
            diffs.append(a["nmse"] - b["nmse"])
            labels.append(band(a["nmse"], b["nmse"]))
            checks.extend(
                band(k, b["per_target"][t]) for t, k in a["per_target"].items()
            )
    return {
        "eligible": len(pairs),
        "expected": len(cases),
        "nmse": fmean(a for a, _ in pairs) if pairs else None,
        "reference": fmean(b for _, b in pairs) if pairs else None,
        "max_gap": max(map(abs, diffs), default=None),
        "gap": fmean(diffs) if diffs else None,
        "outputs": len(checks),
        "worse_outputs": checks.count("worse"),
        "better_outputs": checks.count("better"),
        **{k: labels.count(k) for k in ("better", "within", "worse")},
    }


def references(
    root: Path,
    task: dict,
    name: str,
    choice: dict,
    first: dict,
    schedules: list,
    panel: dict,
) -> tuple[dict, dict]:
    """Derive physical scaling from the frozen field rather than from a label."""
    bind = task["binding"]
    saved, base, models, proof = predict.load(
        design.ROOT / "run/connected" / bind["public"], bind["selection"]
    )
    team, _ = predict.bind(models[base["order"][0]], saved["primary"], proof, schedules)
    memories = explain.memories(
        team, saved["primary"]["model"], schedules, choice["panel"]["existing"]
    )
    bank = ids.read(root / "early" / name / "bank.json", first["bank"])["value"]
    early_arms = {}
    for arm, a in first["arms"].items():
        key = a["key"]
        record = first["data"][key or "ordinary"]
        early_arms[arm] = a | {
            "offer": (
                bank["candidates"][key]["offer"]
                | {"state": bank["candidates"][key]["state"]}
            )
            if key
            else None,
            "active": record["active"],
            "selected": record["selected"],
            "reason": record["reason"],
            "route": record["route"],
            "stage": record["stage"],
            "work": record["work"],
            "engine": record["engine"],
        }
    return {
        "name": name,
        "document": task["document"],
        "names": bind["names"],
        "panel": task["panel"],
        "targets": [bind["names"][k] for k in team.law.targets],
        "scales": task["scales"],
        "existing": choice["panel"]["existing"],
        "memories": memories,
        "screen": choice["panel"]["counts"],
        "eligible_signed": len(choice["panel"]["offers"]),
        "obstructions": len(choice["inherited_obstructions"]),
        "pre_fit": {"arms": early_arms, "eligible": len(bank["candidates"])},
        **{
            k: choice[k]
            for k in ("shortlist", "decisions", "cost", "proposals", "fits")
        },
    }, traces.series(root, name, team, saved["primary"], schedules, panel)


def excitation(case: dict, requests_: list, predictions: dict, labels: dict) -> dict:
    """Distinguish identical choices from unexcited states using unrounded curves."""
    rows = {}
    for arm in ["algorithm", *[k for k in labels if k.endswith("_hybrid")]]:
        tag = labels[arm]
        current = predictions[tag]
        baseline = predictions[labels["algorithm"]]
        parent = predictions[labels["frozen"]]
        if any(len(seq) != len(requests_) for seq in (current, baseline, parent)):
            raise ValueError("Forecast count differs")
        chosen = case["decisions"][arm]["id"]
        active = None
        if chosen:
            offer = case["fits"][chosen]["offer"]
            name = case["names"][offer["link"][0]]
            active = []
            for e, output in zip(requests_, current, strict=True):
                schedule = e["schedule"]
                signals = schedule["inputs"] | schedule["auxiliaries"]
                if set(output) & set(signals):
                    raise ValueError("Ambiguous source")
                levels = (signals | output)[name]
                if len(levels) != len(schedule["time"]):
                    raise ValueError("Mismatched driver clock")
                active.append(any(v != offer["center"] for v in levels))

        def changes(reference, current=current):
            return [
                i
                for i, (x, y) in enumerate(zip(current, reference, strict=True))
                if x != y
            ]

        rows[arm] = {
            "active": active,
            "from_frozen": changes(parent),
            "from_control": changes(baseline),
        }
    return rows


def _curves(
    case: dict,
    root: Path,
    name: str,
    split: str,
    metrics: dict,
    obs: list,
    public: list,
) -> dict:
    def concise(values):
        return [float(f"{x:.8g}") for x in values]

    data = {
        "time": [e["schedule"]["time"] for e in public],
        "ids": [o["event"] for o in obs],
        "truth": [{k: concise(v) for k, v in o["targets"].items()} for o in obs],
        "predictions": {},
    }
    raw = {}
    for label, ref in metrics["reports"].items():
        saved = ids.read(root / "scored" / split / name / (label + ".json"), ref)[
            "value"
        ]
        raw[label] = [r.get("predicted", {}) for r in saved["events"]]
        data["predictions"][label] = [
            {k: concise(v) for k, v in r.get("predicted", {}).items()}
            for r in saved["events"]
        ]
    data["excitation"] = excitation(case, public, raw, metrics["arms"])
    return data


def summary(
    root: Path, docs: list[Path], scored: str, probed: str
) -> tuple[dict, dict]:
    method = design.method()
    outcomes = ids.read(root / "scored/sealed.json", scored)
    how = ids.read(root / "scored/plan.json", outcomes["plan"])
    if how["implementation"] != ids.sha(Path(evaluate.__file__)):
        raise ValueError("Changed scoring method")
    issued = ids.read(root / "issued/sealed.json", how["issuance"])
    spec = ids.read(root / "issued/plan.json", issued["plan"])
    plan, policies = train.read(root / "train", method, spec["training"])
    models = list(plan["calls"])
    first = early.read(root / "early", method, spec["initial"], models)
    recovered = replay.read(
        root / "recovery", method, spec["initial"], spec["recovery"], models
    )
    revisions = chain.read(
        root / "chain", method, spec["recovery"], spec["revised"], models
    )
    controls = probe.read(root / "probe", method, policies, probed)
    prompts = audit.run(root, docs, models)
    if any(
        content_hash(
            [
                {
                    k: r[k]
                    for k in (
                        "receipt",
                        "tokens",
                        "seed",
                        "model",
                        "mode",
                        "status",
                        "document",
                    )
                }
                | {"states": r["strict"]["states"]}
                for r in prompts["replies"]
                if r["model"] == m
            ]
        )
        != ref
        for m, ref in plan["calls"].items()
    ):
        raise ValueError("Different public answers used for reporting")
    cases = {}
    display = {}
    for split in ("train", "val"):
        index, public, _ = issue.packets(method, split)
        schedules = requests.schedules(method, public)
        private = ids.read(
            issue.REFERENCES[split][0] / "intake/private/outcomes.json",
            index["outcomes"],
        )
        for name, choice in policies.items():
            task = method["tasks"][name]
            key = task["binding"]["public"]
            if split == "train":
                cases[name], simulation = references(
                    root,
                    task,
                    name,
                    choice,
                    first["cases"][name],
                    schedules[key],
                    controls[name],
                )
                replays = {}
                for arm, (tag, ref) in recovered["cases"][name].items():
                    one = ids.read(root / "recovery" / name / (tag + ".json"), ref)[
                        "value"
                    ]
                    result = one["chosen"]
                    replays[arm] = {
                        "original": one["original"],
                        "reason": one["reason"],
                        "trials": one["trials"],
                        "terminal": one["terminal"],
                        "addition": one["addition"],
                        "numerics": result["replay"] if result else None,
                    }
                cases[name]["recovered"] = replays
                chosen = {}
                for arm, result in revisions["cases"][name].items():
                    if not result:
                        chosen[arm] = None
                        continue
                    saved = chain.check(
                        root / "chain" / name, result["checkpoint"], result["receipt"]
                    )
                    chosen[arm] = result | {
                        "reason": saved.get("reason"),
                        "metrics": saved.get("metrics"),
                        "roles": saved.get("roles", []),
                        "transfer": traces.revised_transfer(
                            saved,
                            cases[name]["pre_fit"]["arms"][arm]["offer"],
                            schedules[key],
                        )
                        if result["active"]
                        else None,
                        "effort": saved.get("effort"),
                        "final_id": (saved.get("rule") or {}).get("choice"),
                    }
                cases[name]["revised"] = chosen
                if controls[name]["states"] != cases[name]["memories"]:
                    raise ValueError(
                        "Training-only intervention used a different state"
                    )
                cases[name]["probe"] = controls[name]
                display[name] = {}
            slot = ids.read(
                root / "scored" / split / name / "index.json",
                outcomes["panels"][split][name],
            )
            cases[name][split] = slot
            display[name][split] = _curves(
                cases[name],
                root,
                name,
                split,
                slot,
                private["answers"][key],
                public["batch"][key],
            )
            if split == "train":
                display[name]["traces"] = traces.checked(
                    simulation,
                    cases[name],
                    display[name][split]
                    | {"truth": [o["targets"] for o in private["answers"][key]]},
                )
    ordered = list(cases.values())
    comparisons = {}
    for arm in ordered[0]["val"]["arms"]:
        targets = [
            "frozen",
            "early_algorithm" if arm.startswith("early_") else "algorithm",
        ]
        if arm.startswith("replay_"):
            targets = ["frozen", "replay_archive", "replay_algorithm"]
        if arm.startswith("chain_"):
            targets = ["frozen", "chain_archive", "chain_algorithm"]
        comparisons[arm] = {ref: contrast(ordered, arm, ref) for ref in targets}
    return {
        "frozen": method[ids.DIGEST],
        "training": spec["training"],
        "construction": spec["initial"],
        "recovery": spec["recovery"],
        "revised": spec["revised"],
        "probed": probed,
        "issued": how["issuance"],
        "scored": scored,
        "cases": ordered,
        "comparisons": comparisons,
        "models": models,
        "prompts": prompts["summary"],
        "coverage": coverage.summarize(prompts["replies"]),
        "two_models": coverage.paired(prompts["replies"]),
        "replies": prompts["replies"],
    }, display


def safe_json(value: dict) -> str:
    """Embed inert data without allowing markup from a provider into the page."""
    return (
        json.dumps(value, separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def channel_control(root: Path, docs: list[Path], stats: dict) -> dict:
    """Keep the later question outside the immutable numerical experiment."""
    checks = {}
    for model in stats["models"]:
        plan, mapping = names.materials(docs, model)
        audit_result = names.audit(root / "names" / model, plan, mapping)
        if {e["document"] for e in audit_result["ledger"]} != {
            v["document"] for v in stats["cases"]
        }:
            raise ValueError("Document set changed for the channel-only experiment")
        checks[model] = audit_result
    return checks


def posthoc(root: Path, stats: dict, ref: str) -> dict:
    """Join decisions to already scored models. Never select from these scores."""
    method = design.method()
    revised = chain.read(
        root / "chain", method, stats["recovery"], stats["revised"], stats["models"]
    )
    decisions = portfolio.read(
        root / "portfolio",
        method,
        [stats[k] for k in ("construction", "recovery", "revised")],
        ref,
        revised["cases"],
    )
    for case in stats["cases"]:
        for arm, test in decisions[case["name"]].items():
            for key, name in (
                ("incumbent_nmse", "frozen"),
                ("alternative_nmse", "chain_" + arm),
            ):
                if test[key] is None:
                    continue
                check = position(case["train"], name)
                if (
                    not check
                    or check["fallbacks"]
                    or not math.isclose(
                        check["nmse"],
                        test[key],
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                ):
                    raise ValueError("Unmatched portfolio training trajectories")
    substitutions = {
        v["name"]: ablation.audit(
            root, v["name"], revised["cases"][v["name"]], v["pre_fit"]["arms"]
        )
        for v in stats["cases"]
    }
    return {"receipt": ref, "rows": decisions, "substitutions": substitutions}


def build(
    root: Path,
    docs: list[Path],
    scored: str,
    probed: str,
    folder: Path,
    *,
    include_names: bool = False,
    portfolio_ref: str | None = None,
):
    stats, series = summary(root, docs, scored, probed)
    folder.mkdir(parents=True, exist_ok=True)
    data = ids.write(folder / "summary.json", locks.plain(stats))
    extra = channel_control(root, docs, stats) if include_names else {}
    template = Path(__file__).with_name("viewer.html").read_text()
    if template.count("__RESULTS__") != 1:
        raise ValueError("Malformed template")
    (folder / "REPORT.html").write_text(
        template.replace(
            "__RESULTS__",
            safe_json(
                {
                    "summary": data,
                    "curves": series,
                    "names": extra,
                    "portfolio": posthoc(root, stats, portfolio_ref)
                    if portfolio_ref
                    else {},
                }
            ),
        )
    )
    return data[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("scored")
    cli.add_argument("docs", nargs="+", type=Path)
    cli.add_argument("--probed", required=True)
    cli.add_argument("--folder", type=Path, default=None)
    cli.add_argument("--include-names", action="store_true")
    cli.add_argument("--portfolio-ref")
    args = cli.parse_args()
    print(
        build(
            args.root,
            args.docs,
            args.scored,
            args.probed,
            args.folder or args.root / "review",
            include_names=args.include_names,
            portfolio_ref=args.portfolio_ref,
        )
    )
