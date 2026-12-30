"""One independently checkpointed initial fit, optional function turn and controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import inputs

from . import registry, training


@dataclass(frozen=True)
class Job:
    """A case key locates files. Only the public packet and reply reach the solver."""

    root: Path
    packet: Path
    request: Path
    case: str
    rep: int | None
    study: str
    initial: str | None
    commitment: dict

    @property
    def name(self) -> str:
        return self.case + "/" + ("algorithm" if self.rep is None else f"s{self.rep}")

    @property
    def home(self) -> Path:
        return self.root / "fits" / self.name

    @property
    def receipt(self) -> Path:
        return self.home / "screened.json"

    def bind(self) -> dict:
        if inputs.fingerprint(self.packet, self.request) != self.commitment:
            raise ValueError("Training input substitution")
        return {
            "study": self.study,
            "name": self.name,
            "initial": self.initial,
            "job_code": ids.sha(Path(__file__)),
            "methods": ids.sha(Path(training.__file__)),
        }


def _outbox(path: Path, tag: str, rep: int) -> dict:
    """A later reply may already have arrived. Rebuild the earlier pause receipt."""
    plan = p.load(path / "language/1/plan.json", tag)
    p.validate(plan)
    ids.read(path / "screen.json", plan["previous"])
    if plan["profile"] != p.profile(registry.MODEL, rep) or plan["turn"] != 1:
        raise ValueError("Bad conditional function request")
    return {"pending": tag, "screen": plan["previous"]}


def _advance(j: Job, verify: bool) -> dict:
    packet, request, dest = j.packet, j.request, j.home
    base, left, right = (dest / d for d in ("frozen", "library", "successor"))
    reply = training.transfer(j.root, "initial", j.initial) if j.initial else None
    identity = j.bind() | {"reply": reply[1] if reply else None}
    graph = training.timed(
        dest,
        "frozen",
        identity,
        lambda replay: training.base_fit(packet, request, base, j.rep, reply, replay),
        verify,
    )
    original = graph["result"][p.SEAL]
    args = packet, request, base, original
    parent = identity | {"parent": original}
    control = training.timed(
        dest,
        "library",
        parent,
        lambda replay: training.continuation(*args, left, "library", replay),
        verify,
    )
    result = {"frozen": graph, "library": control}
    if j.rep is None:
        return result
    lib = control["result"]

    def attempt(replay):
        if replay and lib["would_ask"]:
            old = p.load(dest / "work/offer/complete.json")
            return _outbox(right, old["result"]["pending"], j.rep)
        return training.continuation(*args, right, "auto", replay)

    auto = training.timed(dest, "offer", parent, attempt, verify)
    prefix = training.check_pair(left, right, lib, auto["result"], original)
    if ("pending" in auto["result"]) != lib["would_ask"]:
        raise ValueError("Invitation differs between equally budgeted arms")
    return result | {"offer": auto, "prefix": prefix}


def screen(j: Job, verify: bool) -> str:
    """Make a complete pair through the first evidence-based invitation, if any."""
    with _lock(j.home):
        if j.receipt.exists() and not verify:
            return cached(j)[0]
        record = {"binding": j.bind(), "actions": _advance(j, verify)}
        return p.save(j.receipt, record, verify=verify)


def cached(j: Job, expected: str | None = None) -> tuple[str, dict]:
    """Fast resume. The final scientific lock also requires full reverse replay."""
    row = p.load(j.receipt, expected)
    if j.bind() != row["binding"]:
        raise ValueError("Wrong run identity")
    actions = row["actions"]
    for k, work in actions.items():
        if k == "prefix":
            continue
        record = p.load(j.home / "work" / k / "complete.json", work["receipt"])
        if work != record | {"receipt": p.digest(record)}:
            raise ValueError("Changed measured work")
        p.load(j.home / "work" / k / "start.json", record["reservation"])
        out = work["result"]
        directory = j.home / ("successor" if k == "offer" else k)
        if "pending" in out:
            if j.rep is None or _outbox(directory, out["pending"], j.rep) != out:
                raise ValueError("Mismatched invitation")
        else:
            ids.read(directory / "result.json", out[p.SEAL])
    return p.digest(row), actions


def complete(j: Job, screened: str, verify: bool) -> dict:
    """Bind both the physical receipt history and the logical serving models."""
    if verify and screen(j, True) != screened:
        raise ValueError("Divergent replay")
    with _lock(j.home):
        _, actions = cached(j, screened)
        original = actions["frozen"]["result"][p.SEAL]
        library = actions["library"]["result"]
        winners = [original, library[p.SEAL]]
        record = {"source": screened}
        if j.rep is not None:
            value = actions["offer"]["result"]
            left, right = j.home / "library", j.home / "successor"
            if "pending" in value:
                reply = training.transfer(j.root, "function", value["pending"])
                record["continuation"] = training.timed(
                    j.home,
                    "answer",
                    {"parent": screened, "reply": reply[1]},
                    lambda replay: training.continuation(
                        j.packet,
                        j.request,
                        j.home / "frozen",
                        original,
                        right,
                        "auto",
                        replay,
                        reply,
                    ),
                    verify,
                )
                value = record["continuation"]["result"]
            if (
                training.check_pair(left, right, library, value, original)
                != actions["prefix"]
            ):
                raise ValueError("Different pre-request opportunity")
            winners.append(value[p.SEAL])
        selections = dict(zip(training.arm_names(j.rep), winners, strict=True))
        digest = p.save(
            j.home / "done.json", record | {"models": selections}, verify=verify
        )
        return {"receipt": digest, "models": selections}
