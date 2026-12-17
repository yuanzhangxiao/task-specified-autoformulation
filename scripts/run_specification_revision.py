"""Training-only perturbations of input-response clauses and optional fit replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import common_admission as gates
from autoformalism.research import common_construction as search
from autoformalism.research import common_input_revision as routes
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import public_interpretation as language
from autoformalism.research import specification_revision as revision
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as transport
from scripts import run_common_construction as construction
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/specification-revision-20261216")
ERROR_SD = (0.01, 0.1, 0.5)


def diagnose(contract: dict, rows: list[dict]) -> dict:
    """Project one use obligation at a time, without consulting a graph or fit."""
    units = {
        n: float(np.std(np.concatenate([r["targets"][n] for r in rows])))
        for n in contract["targets"]
    }
    screens = {
        str(level): revision.screen(
            rows,
            initialization=contract["initialization_mode"],
            errors={k: v * level for k, v in units.items()},
        )
        for level in ERROR_SD
    }
    result = {}
    for name in sorted(contract["required_inputs"]):
        ev = screens[str(ERROR_SD[0])][name]
        result[name] = {
            "evidence": ev,
            "sensitivity": {k: sorted(s[name]["excluded"]) for k, s in screens.items()},
            "cases": {
                k: revision.decide(c, ev) for k, c in revision.variants(name).items()
            },
        }
    return result


def _trial(child, fit, finding, before, contract, rows):
    """Refit only the edited parameters and recheck every existing guard."""
    pre = search.preflight(contract, child, rows)
    trial = {"status": "excluded"}
    verdict = {"reasons": pre["reasons"]}
    if not pre["reasons"]:
        trial = edits.fit_edit(child, fit, finding["pairs"], rows)
        if trial["status"] == "fitted":
            audit = edits.validate_edit(contract, child, trial, finding, before, rows)
            verdict = gates.finalize(child, trial, contract, rows, audit)
        else:
            verdict = {"reasons": ["contrast optimization failed"]}
    return {"spec": child, "fit": trial, "audit": verdict, "preflight": pre}


def _redo(spec, fit, contract, rows):
    """The graph and residuals choose the driver, endpoint and candidate edits."""
    parent = spec | {"formula": spec["formula"] | {"parameters": fit["parameters"]}}
    before = gates.replay(parent, fit, rows, "train", contract) | {
        "scales": fit["scales"]
    }
    finding = routes.nominate(parent, rows, replay=before)
    candidates = finding.pop("candidates")
    attempts = {
        c["revision"]["form"]: _trial(c, fit, finding, before, contract, rows)
        for c in candidates
    }
    return {"finding": finding, "attempts": attempts}


def _archive(source, settings):
    """Check the sealed training references without loading evaluation results."""
    plan = sealed_read(source / "plan.json")
    for key in ("inputs", "releases", "repair", "fit", "runtime"):
        if plan["settings"][key] != settings[key]:
            raise ValueError(f"Training archive differs for {key}")
    records, decision = construction._decision(source, plan)
    receipt = sealed_read(source / "frozen.json")
    digest = receipt.pop("artifact_sha256")
    if decision != receipt:
        raise ValueError("Upstream training freeze differs")
    return plan, records, digest, decision["receipts"]


def _replay(root, source, settings, data, diagnosis):
    """Keep every parent and vector. No aggregate champion or majority vote."""
    plan, records, digest, receipts = _archive(source, settings)
    portfolio = {}
    for key, job in sorted(plan["jobs"].items()):
        record = records[key]
        task = job["task"]
        contract = settings["inputs"][task]["contract"]
        spec, fit = job["spec"], record["fit"]
        branch = portfolio[key] = {
            "task": task,
            "receipt": receipts[key],
            "training": settings["inputs"][task]["training"],
            "spec": spec,
            "fit": fit,
            "initial_reasons": record["initial"]["reasons"],
        }
        if branch["initial_reasons"]:
            branch["status"] = "upstream_review"
            continue
        rows = data[task]
        witnesses = [
            d["evidence"]
            for d in diagnosis["tasks"][task].values()
            if d["evidence"]["excluded"]
        ]
        if witnesses:
            replay = gates.replay(spec, fit, rows, "train", contract)
            if replay["reasons"]:
                branch.update(
                    status="upstream_review", replay_reasons=replay["reasons"]
                )
                continue
            branch["checks"] = [
                guard
                for e in witnesses
                for guard in revision.audit_predictions(e, replay["curves"])
            ]
        missing = routes.inventory(spec, rows)["unused_inputs"]
        if len(missing) != 1:
            branch["status"] = "covered" if not missing else "multiple_omissions"
            continue
        result = checkpoint(
            root / "branches",
            key,
            content_hash([diagnosis["artifact_sha256"], digest, key]),
            lambda spec=spec, fit=fit, contract=contract, rows=rows: _redo(
                spec, fit, contract, rows
            ),
        )
        branch.update(
            status="replayed",
            driver=result["finding"]["driver"],
            replay=content_hash(result),
        )
        print(key, result["finding"]["reason"], list(result["attempts"]), flush=True)
    return sealed_write(
        root / "portfolio.json",
        {
            "upstream": digest,
            "plan": plan["artifact_sha256"],
            "diagnosis": diagnosis["artifact_sha256"],
            "branches": portfolio,
        },
    )


def _interpret(root, replies, diagnosis, data):
    """Replay only the input-use field. Do not infer anything from a missing reply."""
    index = sealed_read(replies / "index.json")
    plan = transport._load(replies)
    if index["requests"] != plan["sha256"]:
        raise ValueError("Interpreter request archive differs")
    answers = transport.responses(replies)
    records = {}
    for task, drivers in diagnosis["tasks"].items():
        label = index["tasks"][task]["interpretation"]
        path = construction.base.PUBLIC / diagnosis["settings"]["releases"][task]
        text = (path / "proposer_prompt.txt").read_text()
        req = language.request(text, data[task])
        if transport.worker.request(label, **req) != plan["requests"][label]:
            raise ValueError("Interpreter request differs from training packet")
        if label not in answers:
            records[task] = {"label": label, "status": "no_valid_reply", "inputs": {}}
            continue
        inputs = {}
        for name, d in drivers.items():
            state = answers[label]["inputs"][name]
            # Unclear is an abstention. It places no restriction on response.
            allowed = {
                "unclear": revision.ALL,
                "forbidden": (revision.NONE,),
                "required": (revision.NOW, revision.PAST),
            }[state]
            clause = revision.Clause(name, (allowed,))
            inputs[name] = {
                "answer": state,
                "decision": revision.decide(clause, d["evidence"]),
            }
        records[task] = {
            "label": label,
            "status": "parsed",
            "inputs": inputs,
            "reply_sha256": content_hash(answers[label]),
        }
    return sealed_write(
        root / "interpreted.json",
        {
            "diagnosis": diagnosis["artifact_sha256"],
            "requests": plan["sha256"],
            "tasks": records,
        },
    )


def _summarize(root, diagnosis, portfolio, interpreted):
    groups = {}
    fits = Counter()
    trials = Counter()
    checks = Counter()
    if portfolio:
        for key, b in portfolio["branches"].items():
            fits[b["status"]] += 1
            if b.get("checks"):
                checks["audited"] += 1
                for k in ("same_direction", "within_contrast_tolerance"):
                    checks[k] += int(all(g[k] for g in b["checks"]))
            if b["status"] != "replayed":
                continue
            trial = sealed_read(root / "branches" / f"{key}.json")["result"]
            if content_hash(trial) != b["replay"]:
                raise ValueError("Revision checkpoint differs")
            groups.setdefault((b["task"], b["driver"]), {})[key] = trial
            for form, t in trial["attempts"].items():
                outcome = "failed" if t["audit"]["reasons"] else "passed"
                trials[f"{form}_{outcome}"] += 1
    counts, actions, numerical = Counter(), Counter(), Counter()
    advice = {}
    for task, drivers in diagnosis["tasks"].items():
        advice[task] = {}
        for name, d in drivers.items():
            for case in d["cases"].values():
                counts[case["confidence"]] += 1
                actions[case["action"]] += 1
            a = revision.numerical_advice(d["evidence"], groups.get((task, name), {}))
            advice[task][name] = a
            numerical[a["confidence"]] += 1
    totals = {
        "tasks": len(advice),
        "unsupported": len(diagnosis["settings"]["abstentions"]),
        "inputs": sum(numerical.values()),
        "clauses": sum(counts.values()),
        "confidence_by_clause": dict(counts),
        "actions": dict(actions),
        "numerical_by_input": dict(numerical) if portfolio else {},
        "upstream": dict(fits),
        "contrast_checks": dict(checks),
        "trials": dict(trials),
        "archived_20b": dict(
            Counter(
                (v["answer"] + "_" + v["decision"]["judgement"])
                for t in (interpreted or {}).get("tasks", {}).values()
                for v in t["inputs"].values()
            )
        ),
    }
    return sealed_write(
        root / "report.json",
        {
            "diagnosis": diagnosis["artifact_sha256"],
            "portfolio": portfolio["artifact_sha256"] if portfolio else None,
            "interpreted": interpreted["artifact_sha256"] if interpreted else None,
            "numerical": advice if portfolio else {},
            "totals": totals,
        },
    )


def run(root: Path, source: Path | None, replies: Path | None = None) -> dict:
    """Seal the data-only decisions before reading a single fitted parameter."""
    with _lock(root):
        s, data = construction.inputs(suite=True)
        settings = {
            k: s[k]
            for k in (
                "source",
                "launchers",
                "runtime",
                "releases",
                "inputs",
                "abstentions",
            )
        } | {
            "protocol": "input-response-revision-1",
            "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "error_sd": list(ERROR_SD),
        }
        tasks = {}
        for task, item in s["inputs"].items():
            tasks[task] = checkpoint(
                root / "evidence",
                task,
                content_hash([settings, task]),
                lambda item=item, task=task: diagnose(item["contract"], data[task]),
            )
        diagnosis = sealed_write(
            root / "diagnosis.json", {"settings": settings, "tasks": tasks}
        )
        interpreted = _interpret(root, replies, diagnosis, data) if replies else None
        portfolio = _replay(root, source, s, data, diagnosis) if source else None
        return _summarize(root, diagnosis, portfolio, interpreted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=construction.SUITE_ROOT)
    parser.add_argument("--observations-only", action="store_true")
    parser.add_argument("--replies", type=Path, help="Optional sealed 20B archive")
    args = parser.parse_args()
    report = run(
        args.root, None if args.observations_only else args.source, args.replies
    )
    print(json.dumps(report["totals"], indent=2))
    print(report["artifact_sha256"])


if __name__ == "__main__":
    main()
