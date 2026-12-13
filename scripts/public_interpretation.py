"""Run the public-language experiment and a separate bounded expansion pilot."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import public_family_extension as ext
from autoformalism.research import public_interpretation as language
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as transport
from scripts import run_common_construction as run

ROOT = Path("output/public-interpretation-20b-20261212")
REFERENCE = run.SUITE_ROOT


def packets(reference: Path = REFERENCE) -> tuple[dict, dict, dict]:
    """Use only the old sealed training package and original public prompts."""
    plan = sealed_read(reference / "plan.json")
    settings = plan["settings"]
    frozen = sealed_read(reference / "frozen.json")
    archive = sealed_read(reference / "training_models.json")
    if (
        archive["frozen"] != frozen["artifact_sha256"]
        or frozen["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError("Baseline seals differ")
    labels, requests, trials, tasks = {}, {}, {}, {}
    for task, release in sorted(run.releases().items()):
        packet = run.base.PUBLIC / release
        prompt = (packet / "proposer_prompt.txt").read_text()
        rows = run.base.events(packet, "train")
        item = (settings["inputs"] | settings["abstentions"])[task]
        if (
            content_hash(prompt) != item["prompt"]
            or content_hash(rows) != item["training"]
        ):
            raise ValueError("Public development release changed")
        req = language.request(prompt, rows)
        label = labels.setdefault(content_hash(req), f"p{len(labels):02}")
        requests[label] = req
        tasks[task] = {"interpretation": label}
        if "contract" in item:
            key = frozen["leaders"]["24"][task]
            model = archive["models"][key]
            trial = ext.request(item["contract"], model, None, rows)
            tasks[task]["incumbent"] = key
            if trial:
                label = f"e{len(trials):02}"
                tasks[task]["expansion"] = label
                trials[label] = trial
                requests[label] = {k: trial[k] for k in ("messages", "schema")}
    return requests, trials, {"tasks": tasks, "baseline": archive["artifact_sha256"]}


def prepare(root: Path = ROOT) -> dict:
    requests, trials, index = packets()
    manifest = transport.prepare(root, requests)
    return sealed_write(
        root / "index.json",
        index | {"requests": manifest["sha256"], "trials": content_hash(trials)},
    )


def _fallback(settings, data, index, replies):
    """Keep prior successes unchanged. Only failed contracts may be replaced."""
    resolved = {}
    for task, failure in settings["abstentions"].items():
        packet = run.base.PUBLIC / settings["releases"][task]
        text = (packet / "proposer_prompt.txt").read_text()
        rows = run.base.events(packet, "train")
        label = index["tasks"][task]["interpretation"]
        try:
            if label not in replies:
                raise ValueError("No valid structured interpretation")
            contract = language.compile_reply(text, rows, replies[label])
        except language.Unsupported as exc:
            failure.update(stage="unsupported", detail=str(exc))
        except ValueError as exc:
            failure.update(stage="interpretation", detail=str(exc))
        else:
            resolved[task] = {k: failure[k] for k in ["prompt", "training"]}
            resolved[task].update(contract=contract, proposer=label)
            data[task] = rows
    # Protected tasks are trained separately, with the identical policy.
    settings["inputs"] = resolved
    settings["abstentions"] = {
        k: v for k, v in settings["abstentions"].items() if k not in resolved
    }
    return settings, {k: data[k] for k in resolved}


def _controls(root: Path) -> dict:
    """Compare the new full training run against every earlier fit and revision."""
    current, results, decision, _ = run.verified(root / "controls", suite=True)
    prior = sealed_read(REFERENCE / "plan.json")
    original, choices = run._decision(REFERENCE, prior)
    old = sealed_read(REFERENCE / "frozen.json")
    if old != choices | {"artifact_sha256": content_hash(choices)}:
        raise ValueError("Reference fit receipts changed")
    if (
        prior["jobs"] != current["jobs"]
        or original != results
        or old["ordered"] != decision["ordered"]
    ):
        raise ValueError("Prior search changed before enabling the fallback")
    return decision


def _settings(root: Path):
    import hashlib

    index = prepare(root)
    audit = transport.audit(root)
    if any(v["status"] in ("pending", "reserved") for v in audit.values()):
        raise ValueError("Provider batch still incomplete")
    replies = transport.responses(root)
    settings, train = _fallback(*run.inputs(suite=True), index, replies)
    settings.update(
        protocol="public-interpretation-fallback-1",
        responses=content_hash(replies),
        calls=content_hash(audit),
        index=index["artifact_sha256"],
        launcher=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    return settings, train, replies


def _families(root: Path, replies: dict) -> tuple[dict, dict]:
    from scripts import public_expansion as families

    grid = root / "grid"
    locked, groups = families.grid(grid)
    policy = sealed_read(grid / "plan.json")
    choices = {}
    for task, meta in policy["tasks"].items():
        label = meta["expansion"]
        choices[task] = families.select(
            groups[label], meta["candidates"], replies.get(label)
        )
        # Two reporting controls, locked before validation. Neither can be
        # recommended. Separate the cost of event protection from the 5% hurdle.
        candidates = groups[label]
        for key in ("lowest_train", "best_admissible"):
            options = [
                (candidates[n]["audit"]["nmse"], n)
                for n in meta["candidates"]
                if candidates[n]["audit"]["nmse"] is not None
                and (key == "lowest_train" or not candidates[n]["audit"]["reasons"])
            ]
            choices[task][key] = min(options)[1] if options else None
    return {"grid": locked["artifact_sha256"], "choices": choices}, groups


def _freeze(root: Path, workers: int):
    """Verify the choices before any access to held-out data."""
    from concurrent.futures import ProcessPoolExecutor

    if workers not in range(13):
        raise ValueError("Expected 0-12 workers")
    controls = _controls(root)
    settings, rows, replies = _settings(root)
    extra = root / "new"
    if workers:
        plan = run._plan(extra, settings, rows)
        jobs = [
            (
                extra,
                key,
                job,
                content_hash([plan["artifact_sha256"], key]),
                settings["inputs"][job["task"]]["contract"],
                rows[job["task"]],
                settings["fit"],
                settings["intermediate"],
            )
            for key, job in plan["jobs"].items()
            if not (extra / "fits" / f"{key}.json").exists()
        ]
        if jobs:
            with ProcessPoolExecutor(workers) as pool:
                list(pool.map(run._worker, jobs))
    else:
        plan = sealed_read(extra / "plan.json")
        if settings != plan["settings"] or not (root / "frozen.json").exists():
            raise ValueError("No matching training freeze")
    records, decision = run._decision(extra, plan)
    frozen = sealed_write(extra / "frozen.json", decision)
    family, groups = _families(root, replies)
    combined = {
        "controls": controls["artifact_sha256"],
        "new": frozen["artifact_sha256"],
        "leaders": controls["leaders"]["24"] | frozen["leaders"]["24"],
        "family": family,
    }
    return (
        sealed_write(root / "frozen.json", combined),
        plan,
        records,
        frozen,
        rows,
        replies,
        groups,
    )


def freeze(root: Path, workers: int) -> dict:
    """Freeze training decisions or reproduce the lock when workers is zero."""
    with run._lock(root / "new"):
        return _freeze(root, workers)[0]


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "controls", "freeze", "verify"])
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    args = cli.parse_args()
    if args.action == "prepare":
        print(prepare(args.root)["artifact_sha256"])
    elif args.action == "controls":
        run.run(args.root / "controls", args.workers, suite=True)
        print(_controls(args.root)["artifact_sha256"])
    else:
        print(freeze(args.root, args.workers if args.action == "freeze" else 0))
