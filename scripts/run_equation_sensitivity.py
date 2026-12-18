"""Screen additional equations and confirm nominations on protected training fits."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_coupled_refits as previous
from scripts import sensitivity_refit as refit
from scripts.run_public_cstr_discovery import checkpoint


def implementation():
    """Pin engine code, the protected campaign and all new numerical routines."""
    modules = (
        previous,
        refit,
        refit.audit,
        refit.solver,
        previous.load_coupled_fit,
        previous.load_feedback_fit,
        previous.review,
        previous.audit.compensating_paths,
        previous.run_feedback_probes,
        refit.solver.refit_feedback,
        refit.audit.protected_response,
        refit.audit.release,
        refit.sensitivity,
        refit.sensitivity.equation_scopes,
    )
    return content_hash(
        [
            _runtime(),
            Path(__file__).read_text(),
            [Path(m.__file__).read_text() for m in modules],
            {
                p.name: content_hash(p.read_text())
                for p in sorted(Path(refit.sensitivity.__file__).parent.glob("*.py"))
            },
        ]
    )


def _prepare(folder, source, pin, attempts, pool):
    label, packet, original, evidence, advice, budget = source
    pin = content_hash([pin, *source])
    study = checkpoint(
        folder, "screen", pin, lambda: refit.screen(packet, original, evidence, advice)
    )
    print(label, study["status"], (study.get("chosen") or {}).get("add"), flush=True)
    for arm, t in reversed(refit.arms(study).items()):
        inputs = (
            folder,
            pin,
            packet,
            original,
            evidence,
            study["focus"],
            arm,
            t["keys"],
            budget,
        )
        shots = [pool.submit(refit.solve, (*inputs, start)) for start in (0, 1)]
        attempts.append((label, inputs, shots))
    return {
        "status": study["status"],
        "focus": study.get("focus"),
        "attempts": {},
        "screen": content_hash(study),
        "choice": packet["choice_sha256"],
    }


def run(args):
    coverage = sealed_read(args.feedback / "coverage.json")
    rows = coverage["rows"]
    if (
        not coverage["training_only"]
        or coverage["changes_decisions"]
        or sorted(r["label"] for r in rows)
        != previous.load_feedback_fit.labels(args.source)
        or args.budget < 2
        or args.workers < 1
    ):
        raise ValueError("Invalid training inventory or budget")
    choices = previous.load_feedback_fit._index(args.source)[1]["choices"]
    if any(r["choice_sha256"] != choices[r["label"]] for r in rows):
        raise ValueError("Coverage differs from locked training choices")
    plan = {
        "protocol": "paired-equation-sensitivity-1",
        "implementation": implementation(),
        "training_only": True,
        "changes_decisions": False,
        "coverage": coverage["artifact_sha256"],
        "budget": args.budget,
        "expanded": args.expanded is not None,
    }
    results = {}
    pending = []
    with _lock(args.out), ProcessPoolExecutor(max_workers=args.workers) as pool:
        sealed_write(args.out / "plan.json", plan)
        for row in rows:
            label = row["label"]
            if row["status"] != "ready":
                results[label] = {"status": "withheld", "reason": row["status"]}
                continue
            original = previous.load_feedback_fit.load(
                args.source, label, joint=args.joint
            )
            if row["choice_sha256"] != original["choice_sha256"]:
                raise ValueError("Changed locked choice")
            evidence, advice = previous._verify(args.feedback / label, original, row)
            for arm in ["expanded", "original"] if args.expanded else ["original"]:
                packet = (
                    original
                    if arm == "original"
                    else previous.load_coupled_fit.expanded(original, args.expanded)
                )
                key = label + "/" + arm
                source = (key, packet, original, evidence, advice, args.budget)
                results[key] = _prepare(args.out / key, source, plan, pending, pool)
        checks = []
        for label, inputs, shots in pending:
            results_pair = [s.result() for s in shots]
            checks.append(
                (label, inputs[6], pool.submit(refit.inspect, (*inputs, results_pair)))
            )
        for label, arm, job in checks:
            review = job.result()
            results[label]["attempts"][arm] = {
                "agreement": review["agreement"],
                "scores": [a.get("score") for a in review["attempts"]],
                "review": content_hash(review),
            }
            print(label, arm, review["agreement"], flush=True)
        for label, record in results.items():
            if "screen" in record:
                study = sealed_read(args.out / label / "screen.json")["result"]
                if record["screen"] != content_hash(study):
                    raise ValueError("Screen changed during refitting")
                record["comparison"] = refit.interpret(study, record["attempts"])
        if implementation() != plan["implementation"]:
            raise ValueError("Implementation changed during run")
        return sealed_write(args.out / "summary.json", plan | {"results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "feedback", "joint", "expanded"):
        parser.add_argument(
            "--" + name, type=Path, required=name not in ("joint", "expanded")
        )
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    print(run(parser.parse_args())["artifact_sha256"])


if __name__ == "__main__":
    main()
