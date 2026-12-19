"""Public inputs only. Freeze three nested rules before scoring any prediction."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash

from . import blind, challenge, development, flow, language, locks, pipeline, release


def _code() -> dict:
    return {
        "audit": locks.revision("matched", "blind", "challenge"),
        "experiment": development._code(),
    }


def _fit(job: tuple):
    root, path, case, info = job
    folder = blind._packet(path, case, info)
    prompt, rows = release.packet(folder)
    if not language.portable(prompt):
        raise ValueError("Matched challenge requires the portable interface")
    public = content_hash([prompt, rows])
    _, items = development.fit((root, folder, "full", {"public": public, "omit": []}))
    location = root / case / "full"
    models = development._models(location, items)
    outer = sealed_read(location / "export.json")
    if outer["inference"]["status"] != "no_declared_noise_law":
        raise ValueError("This comparison prespecifies noiseless data")
    return case, {
        "public": public,
        "training_ids": [r["trajectory_id"] for r in rows],
        "export": outer["artifact_sha256"],
        "seals": items,
        "choices": {
            k: {j: q[j] for j in ("route", "engine", "reason", "artifact_sha256")}
            for k, q in models.items()
        },
    }


def freeze(root: Path, path: Path, sha: str, workers: int = 1) -> dict:
    cases = challenge.protocol(path, sha)
    code = _code()
    if workers < 1:
        raise ValueError("Need at least one worker")
    pin = locks.pin(
        root, {"protocol": sha, "alternative": 0, "arms": list(development.ARMS)}, code
    )
    jobs = [(root, path, case, info) for case, info in sorted(cases.items())]
    if workers == 1:
        decisions = dict(map(_fit, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            decisions = dict(pool.map(_fit, jobs))
    if code != _code() or cases != challenge.protocol(path, sha):
        raise ValueError("Changed protocol or implementation")
    return sealed_write(root / "locked.json", {"plan": pin, "decisions": decisions})


def _predict(choice: dict, outer: dict, arm: str, events: dict) -> tuple[dict, dict]:
    values = dict.fromkeys(events)
    statuses = dict.fromkeys(events, "abstained")
    if choice["route"] != "abstain":
        fn = flow.predict if choice["engine"] == "continuous" else release.forecast
        for name, signals in events.items():
            try:
                if arm == "final":
                    (prediction,) = pipeline.predict(outer, [signals])
                else:
                    (prediction,) = fn(choice, [signals])
                values[name] = prediction
                statuses[name] = "forecast"
            except (ValueError, ArithmeticError, RuntimeError) as error:
                statuses[name] = "failed: " + str(error)
    return values, statuses


def predict(root: Path, path: Path) -> dict:
    lock = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    cases = challenge.protocol(path, plan["config"]["protocol"])
    if (
        lock["plan"] != plan["artifact_sha256"]
        or plan["code"] != _code()
        or plan["config"]["alternative"] != 0
        or plan["config"]["arms"] != list(development.ARMS)
        or lock["decisions"].keys() != cases.keys()
    ):
        raise ValueError("Incomplete lock")
    submission = {arm: {} for arm in development.ARMS}
    statuses = {arm: {} for arm in development.ARMS}
    for case, info in sorted(cases.items()):
        folder = blind._packet(path, case, info)
        prompt, train = release.packet(folder)
        saved = lock["decisions"][case]
        loc = root / case / "full"
        outer = sealed_read(loc / "export.json")
        arms = development._models(loc, saved["seals"])
        if (
            saved["public"] != content_hash([prompt, train])
            or outer["artifact_sha256"] != saved["export"]
            or outer["public"] != saved["public"]
            or saved["training_ids"] != [r["trajectory_id"] for r in train]
            or any(
                any(q[j] != v for j, v in saved["choices"][k].items())
                for k, q in arms.items()
            )
        ):
            raise ValueError("Decision verification failed")
        events = challenge._inputs(path, case, info, saved)
        for arm, choice in arms.items():
            submission[arm][case], statuses[arm][case] = _predict(
                choice, outer, arm, events
            )
    digests = {}
    for arm, forecasts in submission.items():
        p = root / (arm + ".json")
        if p.exists():
            if release.read_json(p) != forecasts:
                raise ValueError("Prediction changed")
        else:
            atomic_json(p, forecasts)
        digests[arm] = blind.digest(p)
    return sealed_write(
        root / "receipt.json",
        {"lock": lock["artifact_sha256"], "sha256": digests, "statuses": statuses},
    )


def run(root: Path, path: Path, sha: str, workers: int = 1) -> dict:
    with _lock(root):
        freeze(root, path, sha, workers)
        return predict(root, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--challenge", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.challenge, args.sha256, args.workers)["sha256"])
