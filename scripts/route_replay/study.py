"""Read the precommitted, single-public-packet fitting jobs without rerunning them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.formal_task import decode
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import positions
from scripts.graph_release import release


@dataclass(frozen=True)
class Job:
    path: Path
    receipt: dict
    design: dict
    portable: str
    worker: str
    catalog: str
    runtime: dict


def safe(key: str) -> str:
    """Do not accept path aliases in a cross-job index."""
    parts = PurePosixPath(key)
    if (
        not parts.parts
        or str(parts) != key
        or parts.is_absolute()
        or any(
            not q.replace("-", "_").isidentifier() and not q.isalnum()
            for q in parts.parts
        )
    ):
        raise ValueError("Invalid relative job key")
    return key


def roster(pilot: Path, protocol: Path, expected: str) -> dict[str, Job]:
    """The external roster separately pins construction even for failed exports."""
    seals = ids.read(protocol, expected)
    fits = ids.read(pilot / "fit_status.json", seals["fits"])
    plan = ids.read(pilot / "fit_plan.json", fits["plan"])
    stage = ids.read(pilot / "staging.json", plan["staging"])
    if (
        fits["code"] != ids.sha(pilot / "collect.py")
        or plan["worker"] != ids.sha(pilot / "fit_one.py")
        or plan["driver"] != ids.sha(pilot / "run_fits.py")
        or stage["plan"] != ids.sha(pilot / "PLAN.md")
        or stage["stage"] != ids.sha(pilot / "stage.py")
        or not fits["tasks"]
        or not fits["tasks"].keys()
        == stage["tasks"].keys()
        == seals["portables"].keys()
    ):
        raise ValueError("Incomplete or changed historical study")
    live = runtime()
    return {
        safe(k): Job(
            pilot / "tasks" / safe(k),
            ids.read(pilot / "receipts" / (safe(k) + ".json"), digest),
            stage["tasks"][k],
            seals["portables"][k],
            plan["worker"],
            stage["catalog"],
            live,
        )
        for k, digest in fits["tasks"].items()
    }


def runtime() -> dict:
    """The registered source-file set excludes additions outside the old engine."""
    return ids.runtime(ids.engine_files(ids.rules()["construction_commit"]))


def packet(job: Job) -> tuple[str, list[dict], dict]:
    """Verify one job's binding, numerical packet and exact declared training events."""
    path, done = job.path, job.receipt
    src = ids.read(path / "source.json", job.design["fit"])
    current = ids.read(path / "run.json", done["run"])
    original = path / "public/packet"
    _, rows = release.packet(original)
    if (
        current["runtime"] != job.runtime
        or current["code"] != job.worker
        or current["fit"] != src[ids.DIGEST]
        or src["catalog"] != job.catalog
        or src["prompt"] != ids.sha(original / "proposer_prompt.txt")
        or src["train"] != ids.sha(original / "train.json")
        or src["rows"] != content_hash(rows)
        or not src["n"] == len(rows) == len(job.design["fit_indices"])
        or len(set(job.design["fit_indices"])) != len(rows)
    ):
        raise ValueError("Different original training packet, engine or fit")
    fit = path / "fit"
    directory, _ = positions.original(fit)
    text, data = release.packet(directory / "packet")
    task = decode(text, data)
    numbered, values, names = positions.number(task, data)
    registration = sealed_read(fit / "review.json")
    ids.exact(registration["tasks"], {"packet"})
    rec = registration["tasks"]["packet"]
    packet, samples = release.packet(fit / "compiled/packet")
    if (
        not registration["training_only"]
        or data != rows
        or task.model_dump() != done["formal"]
        or not done["names"] == names == rec["public_names"]
        or rec["source_sha256"] != src["prompt"]
        or rec["original_training"] != src["rows"]
        or values != samples
        or content_hash(samples) != rec["training"]
        or decode(packet, samples) != numbered
        or content_hash([packet, samples]) != rec["public"]
    ):
        raise ValueError("Changed compiled role, order or preparation")
    return packet, samples, registration


def check_stop(job: Job, record: dict, requests: list[dict], mixed: bool) -> None:
    """Recover only a positively reproduced first-candidate assembly exception."""
    from scripts.phase_c_run import realize

    path, done = job.path, job.receipt
    failure = done["failure"]
    if (
        not mixed
        or failure is None
        or failure["stage"] != "construct_revise_replay"
        or any(done[k] is not None for k in ("verification", "model", "receipt"))
        or any(
            (path / p).exists()
            for p in (
                "done.json",
                "method/method.json",
                "fit/run/source/parents.json",
                "fit/run/connected/manifest.json",
            )
        )
    ):
        raise ValueError("No proven first-model assembly failure")
    (log,) = [p for p in (path / "logs").glob("*.log") if ids.sha(p) == done["log"]]
    trace = log.read_text()
    if (
        "scripts/shape_screen/assemble.py" not in trace
        or "pred = realize.predict(record," not in trace
        or failure["exception"] not in trace
    ):
        raise ValueError("Unrelated terminal failure")
    try:
        realize.predict(record, requests)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        if f"{type(exc).__name__}: {exc}" == failure["exception"]:
            return
        raise ValueError("Different first-model failure") from exc
    raise ValueError("Cannot reproduce the original assembly failure")
