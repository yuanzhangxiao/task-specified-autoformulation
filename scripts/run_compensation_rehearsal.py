"""Apply one automatic paired-output revision to a locked training rehearsal."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import compensating_paths as paths
from scripts import run_response_rehearsal as study
from scripts import score_response_rehearsal as scoring
from scripts import verify_compensation as verify

protected = study.protected_response


def _verified(source: Path, joint: Path) -> tuple:
    """Bind prior receipts to their original code and unchanged training splits."""
    plan = sealed_read(source / "plan.json")
    locked = sealed_read(source / "locked.json")
    previous = sealed_read(joint / "completed.json")
    construction = sealed_read(joint / "plan.json")
    if (
        not plan["policy"].get("protected")
        or not plan["policy"]["training_only"]
        or not construction["policy"]["guarded"]
        or plan["artifact_sha256"] != locked["plan"]
        or plan["reuse"] != previous["artifact_sha256"]
        or previous["plan"] != construction["artifact_sha256"]
        or previous["plan"] != content_hash(plan["construction"])
    ):
        raise ValueError("Expected a locked protected training rehearsal")
    choices = {}
    for name, case in construction["cases"].items():
        _, _, data = study.engine._input(name, [])
        if data != case["data"] or case["splits"] != study.base.splits(data["events"]):
            raise ValueError("Training pool or split changed")
        for fold, omitted in case["splits"].items():
            label = f"{name}/{fold}"
            root = source / label
            choice = sealed_read(root / "choice.json")
            coverage = sealed_read(root / "coverage.json")
            _, _, subset = study.engine._input(name, omitted)
            model = choice["model"]
            if (
                choice["plan"] != locked["plan"]
                or coverage["plan"] != locked["plan"]
                or choice["artifact_sha256"] != locked["choices"].get(label)
                or choice["coverage"] != coverage["artifact_sha256"]
                or coverage["input"] != subset
                or choice["omitted"] != omitted
                or (model is None) != (choice["route"] == "abstain")
                or (
                    model
                    and model["artifact_sha256"]
                    != content_hash(
                        {k: v for k, v in model.items() if k != "artifact_sha256"}
                    )
                )
            ):
                raise ValueError("Unbound training choice")
            if choice["joint"] is not None:
                if previous["decisions"].get(label) != choice["joint"]:
                    raise ValueError("Changed source decision")
                decision, _ = study.original._verify_fold(
                    joint / label,
                    choice["joint"],
                    construction["implementation"],
                    subset,
                    omitted,
                    guarded=True,
                )
                study.audit_training_actions._check_receipts(joint / label, decision)
            elif model or not coverage["screen"]["blockers"]:
                raise ValueError("Expected an evidence abstention")
            choices[label] = choice
    if (
        choices.keys() != locked["choices"].keys()
        or choices.keys() != previous["decisions"].keys()
    ):
        raise ValueError("Incomplete source")
    return locked, plan, choices


def _plan(lock):
    code = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                study,
                study.base,
                protected,
                protected.release,
                study.forecast_domain,
                study.forecast_acceptance,
                paths,
                paths.audit,
                paths.shrink,
                verify,
                study.audit_training_actions,
                study.original,
            )
        ),
    ]
    return {
        "policy": paths.POLICY,
        "source": lock["artifact_sha256"],
        "implementation": study.engine._identity(),
        "scripts": {p.name: content_hash(p.read_text()) for p in code},
    }


def _references(folder, choice, e):
    """Reconstruct all protections with the fit's own integration accuracy."""
    current = choice["model"]
    now = protected.release._check(e, current["fit"]["parameters"])
    if not now or now["fit"] != current["fit"]:
        raise ValueError("Changed trained vector")
    refs = [now]
    if choice.get("recovered"):
        confirmation = choice["confirmation"]
        _, label, arm, shot = study._nominate(choice["trials"])
        spec = arm["spec"] | {
            "formula": arm["spec"]["formula"]
            | {"parameters": shot["shot"]["parameters"]}
        }
        if (
            label != confirmation["parent"]
            or spec != e.spec
            or spec != confirmation["spec"]
            or confirmation["status"] != "protected_agreement"
            or confirmation["reasons"]
            or now["nmse"] != confirmation["row"]["nmse"]
            or not confirmation["stages"][-1]["agreement"]
        ):
            raise ValueError("Changed response nomination")
        decision = sealed_read(folder / "decision.json")
        old = sealed_read(folder / "roster.json")["result"]["candidates"][
            int(label[1:])
        ]
        parent = study._parent(
            folder,
            next(
                b["parent"] for b in decision["branches"] if b["parent"]["id"] == label
            ),
            old,
        )
        if parent["input_sha256"] != content_hash(
            [{"required_inputs": [], **e.contract}, old, e.train]
        ):
            raise ValueError("Changed pre-repair fit")
        restricted = protected.release._check(e, spec["formula"]["parameters"])
        base = protected.release._baseline(
            (old, parent["fit"]), e.contract, e.train, e.substeps
        )
        if (
            not restricted
            or protected.release._losses(restricted, now)
            or paths.fit_protection.violations(base, now)
        ):
            raise ValueError("Previous protections did not replay")
        refs.extend([restricted, base])
    return refs


def _decide(root, folder, task, choice, pin):
    result = {
        k: choice[k]
        for k in ("model", "route", "omitted", "reason", "recovered", "warnings")
        if k in choice
    }
    model = choice["model"]
    if model is None:
        return result | {"status": "previous abstention"}
    if len(model["contract"]["targets"]) < 2:
        return result | {"status": "single output"}
    _, train, _ = study.engine._input(task, choice["omitted"])
    e = protected._engine(
        model["contract"],
        model["spec"],
        train,
        100,
        model["fit"].get("rk4_substeps", 2),
    )
    refs = _references(folder, choice, e)
    _, replay = e.replay({"parameters": model["fit"]["parameters"]})
    curves = replay["curves"]
    signals = [protected.forecast.inputs(r) for r in train]
    if protected.forecast.predict(model, signals) != [r["predicted"] for r in curves]:
        raise ValueError("Changed original forecast")
    evidence = paths.identify(e, refs[0], curves)
    result.update(evidence=evidence, scales=e.scales, original_nmse=refs[0]["nmse"])
    if not evidence["nomination"]:
        return result | {"status": "no supported tradeoff"}
    audit, revision = verify.revise(
        root / "search", pin, e, refs, evidence, {r["trajectory_id"]: r for r in curves}
    )
    result["audit"] = audit
    if not revision:
        return result | {"status": "retained original"}
    warnings = audit["arms"][audit["selected"]]["confirmation"]["warnings"]
    if warnings:
        result["route"] = "warning"
    return result | {
        "status": "revised",
        "model": revision,
        "revision_warnings": warnings,
    }


def _one(job):
    root, joint, label, choice, plan = job
    key = content_hash([plan, label, choice["artifact_sha256"]])
    result = protected.release.checkpoint(
        root / label,
        "selection",
        key,
        partial(_decide, root / label, joint / label, label.split("/")[0], choice, key),
    )
    saved = sealed_write(
        root / label / "choice.json",
        result | {"original": choice["artifact_sha256"], "plan": plan},
    )
    print(label, saved["status"], flush=True)
    return label, saved["artifact_sha256"]


def _score(root: Path, lock, plan, choices):
    """Score both locked policies on all omitted training events. Never reselect."""
    code = [
        scoring,
        scoring.forecast_decision,
        scoring.joint_forecast_score,
        scoring.review,
        scoring.review.prior,
    ]
    key = sealed_write(
        root / "evaluation/plan.json",
        {
            "lock": lock["artifact_sha256"],
            "code": {
                m.__name__: content_hash(Path(m.__file__).read_text()) for m in code
            },
        },
    )
    cases = {}
    for task, case in plan["construction"]["cases"].items():
        _, train, data = study.engine._input(task, [])
        if data != case["data"]:
            raise ValueError("Changed training data")
        rows = {r["trajectory_id"]: r for r in train}
        by_arm = {"original": [], "revised": []}
        decisions = {}
        for fold in case["splits"]:
            label = f"{task}/{fold}"
            before = choices[label]
            after = sealed_read(root / label / "choice.json")
            if (
                after["artifact_sha256"] != lock["choices"][label]
                or after["original"] != before["artifact_sha256"]
                or after["omitted"] != before["omitted"]
                or after["plan"] != lock["plan"]
            ):
                raise ValueError("Changed selection")
            results = {}
            for arm, choice in (("original", before), ("revised", after)):
                if arm == "revised" and after["status"] != "revised":
                    if (
                        choice["model"] != before["model"]
                        or choice["route"] != before["route"]
                    ):
                        raise ValueError("Undeclared forecast edit")
                    scores = results["original"]
                else:
                    scores = scoring._evaluate(task, choice, rows)
                results[arm] = scores
                by_arm[arm].extend(scores["rows"])
            out = sealed_write(
                root / "evaluation" / task / f"{fold}.json",
                {"plan": key["artifact_sha256"], **results},
            )
            decisions[fold] = {
                "evaluation": out["artifact_sha256"],
                "status": after["status"],
                "route": after["route"],
                "review": {
                    k: (v["review"] or {}).get("status") for k, v in results.items()
                },
            }
        cases[task] = {"folds": decisions}
        for arm, events in by_arm.items():
            if sorted(r["event"] for r in events) != sorted(rows):
                raise ValueError("Incorrect omitted event coverage")
            cases[task][arm] = scoring.forecast_decision.summarize(
                events,
                decisions["full"]["route"] != "abstain",
                limit=plan["policy"]["limit"],
            )
    return sealed_write(
        root / "assessment.json",
        {"training_only": True, "evaluation": key["artifact_sha256"], "cases": cases},
    )


def run(
    root: Path, source: Path, joint: Path, workers: int = 1, *, score: bool = False
):
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in (source, joint)
    ):
        raise ValueError("Keep source rehearsals separate")
    with _lock(root):
        original, plan, choices = _verified(source, joint)
        manifest = sealed_write(root / "plan.json", _plan(original))
        jobs = [
            (root, joint, label, c, manifest["artifact_sha256"])
            for label, c in choices.items()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            selected = dict(pool.map(_one, jobs))
        if manifest["artifact_sha256"] != content_hash(_plan(original)):
            raise ValueError("Implementation changed during revision")
        lock = sealed_write(
            root / "locked.json",
            {"plan": manifest["artifact_sha256"], "choices": selected},
        )
        return _score(root, lock, plan, choices) if score else lock


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "joint", "root"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    print(
        run(args.root, args.source, args.joint, args.workers, score=args.score)[
            "artifact_sha256"
        ]
    )
