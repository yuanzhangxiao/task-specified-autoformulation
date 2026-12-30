"""Bind the registered protocol, immutable parent jobs and exploratory prompts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import batch
from scripts.function_revision import exchange, runner
from scripts.model_discovery import inputs
from scripts.scratch_transfer import paired, registry, study, training

from . import arms, opportunity

PLAN = ids.PROJECT / "docs/PHASE_C_PROTECTED_FUNCTIONS_PLAN.md"
PIN = "e25e75403fa8a20e88b585fb6e62a424777d0c3968aa4c8c5481f4d94ee07961"
MODULES = (
    "__init__",
    "diagnosis",
    "directions",
    "opportunity",
    "routes",
    "arms",
    "enrollment",
    "study",
)


def version() -> dict:
    if ids.sha(PLAN) != PIN:
        raise ValueError("Changed registration")
    return {
        "plan": PIN,
        "extension": {
            name: ids.sha(Path(__file__).with_name(name + ".py")) for name in MODULES
        },
    }


def registered() -> list[str]:
    return [
        *registry.ARMS,
        *(f"{arm}.s{r}" for arm in arms.ADDITIONAL for r in registry.REPS),
    ]


def parents(panel: Path, reference: Path, pin: str):
    """Verify the full original lock and schedules commitment but do not open them."""
    lock = p.load(reference / "training/lock.json", pin)
    entry, jobs = study.schedule(panel, reference, lock["enrollment"])
    if (
        entry["manifest"] != lock["manifest"]
        or lock["arms"] != list(registry.ARMS)
        or set(lock["jobs"]) != {j.name for j in jobs}
    ):
        raise ValueError("Different training roster")
    return lock, jobs


def original(j: paired.Job, item: dict):
    """Authenticate both siblings and their common prefix."""
    final = p.load(j.home / "done.json", item["receipt"])
    names = training.arm_names(j.rep)
    pins = item["models"]
    if final["models"] != pins or set(pins) != set(names):
        raise ValueError("Changed serving model")
    _, actions = paired.cached(j, final["source"])
    base = ids.read(j.home / "frozen/result.json", pins[names[0]])
    left = j.home / "library"
    lib = ids.read(left / "result.json", pins[names[1]])
    if (
        lib["parent"] != base[ids.DIGEST]
        or lib["inputs"] != j.commitment
        or base["inputs"] != j.commitment
    ):
        raise ValueError("Changed training ancestry")
    if j.rep is None:
        return base, lib, None
    right = j.home / "successor"
    sibling = ids.read(right / "result.json", pins[names[2]])
    if training.check_pair(left, right, lib, sibling, pins[names[0]]) != actions[
        "prefix"
    ] or sibling["profile"] != p.profile(registry.MODEL, j.rep):
        raise ValueError("Unmatched foundation")
    return base, lib, sibling


@dataclass
class Setup:
    problem: inputs.Problem
    base: dict
    library: dict
    old_reply: dict | None
    where: opportunity.Opportunity
    preflight: str
    question: dict | None


def inspect(j: paired.Job, item: dict, dest: Path, binding: str, verify: bool) -> Setup:
    """Create requests solely on eligible declines, never on old invitations."""
    base, lib, old = original(j, item)
    if old is None:
        raise ValueError("No augmentation on the language-free branch")
    problem = inputs.load(j.packet, j.request)
    record = training.screen_at(j.home / "library", lib)
    where = opportunity.review(problem, lib, record)
    scope = where.details["scope"]
    if (scope == "ordinary") != bool(old["language"]) or (scope == "broader") != bool(
        where.evidence
    ):
        raise ValueError("Broken invitation scope")
    preflight = p.save(
        dest / "screen.json",
        {
            "origin": binding,
            "previous": item["receipt"],
            "details": where.details,
            "evidence": where.evidence,
        },
        verify=verify,
    )
    question = None
    if where.evidence:
        question = exchange.invitation(
            problem.data.brief, old["profile"], preflight, where.evidence
        )
    return Setup(problem, base, lib, old["language"], where, preflight, question)


def _one(j: paired.Job, item: dict, root: Path, binding: str, verify: bool) -> dict:
    dest = root / "fits" / j.name
    info = inspect(j, item, dest, binding, verify)
    tag = None
    if info.question:
        folder = root / "transfers/extra"
        if verify:
            tag = p.digest(info.question)
            p.load(folder / "jobs" / (tag + ".json"), tag)
        else:
            tag = batch.put(folder, info.question)
    details = info.where.details
    return {
        "screen": info.preflight,
        "request": tag,
        "scope": details["scope"],
        "route": details["diagnostic"],
    }


def prepare(
    panel: Path, reference: Path, root: Path, pin: str, workers: int, *, verify=False
):
    if any(root.resolve().is_relative_to(x.resolve()) for x in (panel, reference)):
        raise ValueError("Use a new independent directory")
    lock, jobs = parents(panel, reference, pin)
    context = {
        "previous": pin,
        "manifest": lock["manifest"],
        "method": version(),
        "arms": registered(),
    }
    origin = p.save(root / "origin.json", context, verify=verify)
    tasks = [j for j in jobs if j.rep is not None]
    if verify:
        tasks.reverse()
    reports = study.run_jobs(
        _one, tasks, lambda j: (lock["jobs"][j.name], root, origin, verify), workers
    )
    plans = {k: r["request"] for k, r in reports.items() if r["request"]}
    tag = p.save(
        root / "prepared.json",
        {"origin": origin, "screens": reports, "plans": plans},
        verify=verify,
    )
    directory = root / "transfers/extra"
    batch_pin = None
    if plans:
        if verify:
            batch_pin = p.digest(p.load(directory / "bundle.json"))
            if len(batch.jobs(directory, batch_pin)) != len(set(plans.values())):
                raise ValueError("Wrong number of transfers")
        else:
            batch_pin = registry.bundle(directory, tag, plans)
    return {
        "prepared": tag,
        "batch": batch_pin,
        "extra": len(plans),
        "unique": len(set(plans.values())),
        "reused": sum(r["scope"] == "ordinary" for r in reports.values()),
        "witness": sum(r["route"] == "missing_route" for r in reports.values()),
    }


def language(root: Path, dest: Path, info: Setup, verify: bool):
    """Match the external journal to cached or transferred replies offline."""
    if not info.question:
        return info.old_reply
    tag = p.digest(info.question)
    cache = root / "transfers/extra"
    row = batch.receive(cache / "jobs" / (tag + ".json"), tag)
    reply = (cache / "cache" / tag / "responses.json", row[p.SEAL])
    dialog = runner._dialogue(
        dest,
        info.question["profile"],
        info.base,
        verify,
        False,
        None if verify else reply,
    )
    value = exchange.ask(dialog, info.question)
    if value["replies"] != reply[1] or value["plan"] != tag:
        raise ValueError("Different reply in numerical journal")
    return value
