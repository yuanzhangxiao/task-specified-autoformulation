"""Replay only explicit unspecified-domain cases of a registered public panel."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks, trajectory_function_fitting
from autoformalism.staged_topology import content_hash
from scripts import forecast_decision, matched_locks
from scripts import orion_signed as api
from scripts.graph_release import panel, pool, protected


def _code() -> dict:
    return {
        "api": api.implementation(),
        "joint": api.orion_training._identity(pool.constructor_id()),
        "graph": protected.implementation(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(matched_locks.__file__),
                Path(forecast_decision.__file__),
                Path(forecast_decision.joint_forecast_score.__file__),
            )
        },
    }


def register(root: Path, source: Path, directories: list[Path]) -> dict:
    """Keep source assignments fixed. No loading prior fits, losses or selections."""
    prior = sealed_read(source / "plan.json")
    code = _code()
    if (
        prior["code"]["training"] != code["graph"]
        or prior["config"] != panel.manifest(directories)
        or prior["training_only"] is not True
    ):
        raise ValueError("Changed graph policy or public assignments")
    cases = {}
    for path in directories:
        text, rows = panel.data(path)
        folds = {}
        for key, expected in prior["config"][path.name]["folds"].items():
            train = [r for r in rows if r["trajectory_id"] not in expected["omit"]]
            read = api.joint.prose_reader.incumbent(text, train)
            if not read or api.engine.FREE not in read[1]["target_domains"].values():
                continue
            api.engine.domains(read[1])
            if (
                api.joint.integrated_specification.assess(read[1], train)["status"]
                == "conflict"
            ):
                continue
            folds[key] = expected | {
                "train": [r["trajectory_id"] for r in train],
                "domains": read[1]["target_domains"],
            }
        if folds:
            cases[path.name] = {
                "path": str(path),
                "source": content_hash([text, rows]),
                "folds": folds,
            }
    if _code() != code:
        raise ValueError("Source changed in registration")
    return sealed_write(
        root / "plan.json",
        {
            "protocol": "public-signed-panel-1",
            "training_only": True,
            "prior": prior["artifact_sha256"],
            "packets": len(directories),
            "code": code,
            "cases": cases,
        },
    )


def _index(root: Path) -> tuple[dict, dict]:
    plan = sealed_read(root / "plan.json")
    if plan["code"] != _code():
        raise ValueError("Changed public signed policy")
    entries = {
        f"{name}/{fold}": (Path(case["path"]), entry)
        for name, case in plan["cases"].items()
        for fold, entry in case["folds"].items()
    }
    return plan, entries


def _fit(folder: Path, path: Path, expected: dict, plan: dict) -> dict:
    start = time.monotonic()
    prompt, source = panel.orion_complements.files(path)
    text = prompt.read_text()
    train = matched_locks._subset(source, expected["train"])
    if content_hash([text, train]) != expected["public"]:
        raise ValueError("Changed public fitting complement")
    policy = plan["code"]["graph"]["policy"]
    chosen = api.fit_public(
        folder / "fit",
        text,
        train,
        parents=policy["parents"],
        calls=policy["calls"],
        recovery=policy["recovery"],
        constructor=pool.generate,
        constructor_id=pool.constructor_id(),
    )
    review = None
    item = {
        k: chosen[k]
        for k in ("model", "route", "reason", "stage", "work", "joint_disposition")
    }
    if chosen["model"]:
        if chosen["model"]["contract"]["target_domains"] != expected["domains"]:
            raise ValueError("Public target domains changed")
        review = protected.review(chosen["model"], train)
        if not review["admissible"]:
            item.update(
                route="abstain",
                model=None,
                reason="effective graph fails public or conditional cuts",
            )
    if _code() != plan["code"]:
        raise ValueError("Signed search changed")
    result = sealed_write(
        folder / "export.json",
        item
        | {
            "engine": "signed",
            "public": expected["public"],
            "plan": plan["artifact_sha256"],
            "fit_receipt": chosen["artifact_sha256"],
            "graph_review": review,
        },
    )
    timer = folder / "timing.json"
    if not timer.exists():
        sealed_write(
            timer,
            {"receipt": result["artifact_sha256"], "seconds": time.monotonic() - start},
        )
    return result


def _read(folder: Path, expected: dict, plan: dict) -> dict:
    out = sealed_read(folder / "export.json")
    fit = sealed_read(folder / "fit/choice.json")
    meta = sealed_read(folder / "fit/plan.json")
    if (
        out["plan"] != plan["artifact_sha256"]
        or out["public"] != expected["public"]
        or fit["artifact_sha256"] != out["fit_receipt"]
        or fit["plan"] != meta["artifact_sha256"]
        or meta["public"] != expected["public"]
        or meta["code"] != plan["code"]["joint"]
        or meta["implementation"] != plan["code"]["api"]
        or meta["events"] != expected["train"]
        or (out["model"] is None) != (out["route"] == "abstain")
        or (
            out["model"]
            and (out["model"] != fit["model"] or not out["graph_review"]["admissible"])
        )
    ):
        raise ValueError("Unbound signed export")
    return out


def worker(root: Path) -> None:
    """Single CPU. Independent invocations can share an immutable queue."""
    plan, entries = _index(root)
    for label in sorted(entries, key=lambda k: (not k.endswith("/full"), k)):
        path, entry = entries[label]
        folder = root / label
        try:
            with _lock(folder):
                if (folder / "timing.json").exists():
                    _read(folder, entry, plan)
                    continue
                result = _fit(folder, path, entry, plan)
                print(
                    label, result["route"], result["reason"], result["work"], flush=True
                )
        except RuntimeError as exc:
            if str(exc) != "public fit directory is in use":
                raise


def lock(root: Path) -> dict:
    """Only a complete, immutable inventory permits scoring."""
    plan, entries = _index(root)
    choices = {
        label: _read(root / label, entry, plan)["artifact_sha256"]
        for label, (_, entry) in entries.items()
    }
    return sealed_write(
        root / "locked.json", {"plan": plan["artifact_sha256"], "choices": choices}
    )


def _score(model: dict, route: str, hold: list) -> list[dict]:
    results = []
    trajectory_function_fitting._rows(hold, "train")
    for row in hold:
        base = {"event": row["trajectory_id"], "route": route}
        if model is None:
            results.append(base | {"status": "abstained"})
            continue
        observed = row["targets"]
        try:
            (predicted,) = api.predict(model, [api.inputs(row)])
            scales = model["fit"]["scales"]
            nmse, targets = discovery_checks.error(
                [{"observed": observed, "predicted": predicted}], scales
            )
            fixed = {k: [v[0]] * len(v) for k, v in observed.items()}
            _, reference = discovery_checks.error(
                [{"observed": observed, "predicted": fixed}], scales
            )
            results.append(
                base
                | {
                    "status": "forecast",
                    "nmse": nmse,
                    "per_target": targets,
                    "persistence": reference,
                }
            )
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            results.append(base | {"status": "failed", "reason": str(exc)})
    return results


def score(root: Path) -> dict:
    plan, entries = _index(root)
    locked = sealed_read(root / "locked.json")
    if locked != lock(root):
        raise ValueError("Different comparison")
    cases = {}
    for name, case in plan["cases"].items():
        path = Path(case["path"])
        text, rows = panel.data(path)
        if content_hash([text, rows]) != case["source"]:
            raise ValueError("Changed public outcomes")
        events = []
        folds = {}
        for key in sorted(case["folds"]):
            label = f"{name}/{key}"
            _, expected = entries[label]
            folder = root / label
            result = _read(folder, expected, plan)
            timing = sealed_read(folder / "timing.json")
            if (
                result["artifact_sha256"] != locked["choices"][label]
                or timing["receipt"] != result["artifact_sha256"]
            ):
                raise ValueError("Changed signed result")
            held = [r for r in rows if r["trajectory_id"] in expected["omit"]]
            if held:
                events.extend(_score(result["model"], result["route"], held))
            folds[key] = {k: result[k] for k in ("route", "reason", "work")} | {
                "seconds": timing["seconds"],
                "candidates": sealed_read(folder / "fit/choice.json")["candidates"],
            }
        full = folds.get("full", {}).get("route") in ("original", "warning")
        summary = (
            forecast_decision.summarize(events, full)
            if len(events) == len(rows)
            else None
        )
        cases[name] = {"folds": folds, "events": events, "summary": summary}
    return sealed_write(
        root / "summary.json",
        {"locked": locked["artifact_sha256"], "cases": cases, "training_only": True},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["register", "worker", "lock", "score"])
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path)
    cli.add_argument("directories", type=Path, nargs="*")
    args = cli.parse_intermixed_args()
    if args.command == "register":
        plan = register(args.root, args.source, args.directories)
        print(plan["artifact_sha256"], len(plan["cases"]))
    elif args.command == "worker":
        worker(args.root)
    elif args.command == "lock":
        print(lock(args.root)["artifact_sha256"])
    else:
        print(score(args.root)["artifact_sha256"])
