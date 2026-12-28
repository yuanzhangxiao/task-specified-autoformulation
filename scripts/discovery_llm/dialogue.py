"""Replay signed-off transfers or pause with the next portable request batch."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from scripts.feedback_paths.public import Brief

from . import collect, questions
from . import protocol as p


class Waiting(Exception):
    """Normal offline boundary. Do not issue or fit a substitute model here."""

    def __init__(self, path: Path, pin: str):
        super().__init__(str(path))
        self.path = path
        self.pin = pin


@dataclass
class Dialogue:
    """An outbox per run, with separately pinned replies for every turn."""

    folder: Path
    profile: dict
    verify: bool = False
    live: bool = False
    received: dict[str, dict] = field(default_factory=dict)
    log: list[dict] = field(default_factory=list)
    ids: set[str] = field(default_factory=set)
    records: list[dict] = field(default_factory=list)

    def receive(self, path: Path, pin: str) -> None:
        """Validate against an externally supplied digest before staging any use."""
        batch = p.load(path, pin)
        key = batch["plan"]
        if key in self.received or self.live or self.verify:
            raise ValueError("Repeated transfer or incompatible collection modes")
        self.received[key] = batch

    def ask(self, brief: Brief, turn: int, *, previous=None, evidence=None) -> tuple:
        plan = questions.invitation(
            brief, self.profile, turn=turn, previous=previous, evidence=evidence
        )
        root = self.folder / str(turn)
        path = root / "plan.json"
        pin = p.save(path, plan, verify=self.verify)
        local = root / "responses.json"
        receipt = root / "accepted.json"
        worker = root / "worker"
        batch = self.received.pop(pin, None)
        if batch is None:
            if local.exists():
                batch = p.load(local)
            elif (
                self.verify
                or self.received
                or receipt.exists()
                or (self.folder.parent / "result.json").exists()
            ):
                raise ValueError("Missing or mismatched reply for this turn")
            elif self.live or worker.exists():
                # An interruption during direct collection must not re-export
                # an already attempted turn to a different worker.
                done = collect.collect(
                    path, pin, worker, send=collect.post if self.live else None
                )
                batch = p.load(Path(done["path"]), done[p.SEAL])
            else:
                raise Waiting(path, pin)
        if worker.exists():
            replay = collect.collect(path, pin, worker)
            if replay[p.SEAL] != p.digest(batch):
                raise ValueError("Reply differs from the local collection journal")
        records = questions.decode(brief, plan, batch)
        items = []
        for draw, rec in zip(batch["draws"], records, strict=True):
            attempts = draw["attempts"]
            reply = attempts[-1]["reply"]
            if reply["id"] and reply["id"] in self.ids:
                raise ValueError("Reused response ID between turns")
            if reply["id"]:
                self.ids.add(reply["id"])
            items.append(
                {
                    "slot": rec["seed"],
                    "request": rec["request"],
                    "status": rec["status"],
                    "attempts": len(attempts),
                    "returned_model": reply["model"],
                    "reasoning_reported": reply["reasoning_reported"],
                    "finish": reply["finish"],
                    "usage": reply["usage"],
                    "fingerprint": reply["fingerprint"],
                    "response_id": reply["id"],
                }
            )
        tag = p.save(local, batch, verify=self.verify)
        p.save(receipt, {"plan": pin, "replies": tag}, verify=self.verify)
        self.log.append({"turn": turn, "plan": pin, "replies": tag, "draws": items})
        self.records.extend(records)
        return records

    def check(self) -> None:
        """Detect edits during a fit and reject orphaned or superfluous batches."""
        if self.received:
            raise ValueError("Unused response batch")
        if {d.name for d in self.folder.iterdir()} != {
            str(x["turn"]) for x in self.log
        }:
            raise ValueError("Unexpected dialogue turn")
        for item in self.log:
            where = self.folder / str(item["turn"])
            plan = p.load(where / "plan.json", item["plan"])
            batch = p.load(where / "responses.json", item["replies"])
            collect.check_batch(plan, batch)
            p.save(
                where / "accepted.json",
                {"plan": item["plan"], "replies": item["replies"]},
                verify=True,
            )
