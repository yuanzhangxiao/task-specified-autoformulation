"""Verify the prior training chain in standalone or repeated-panel layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import study
from scripts.guarded_completion import panel as archive_panel
from scripts.guarded_completion import policy as old
from scripts.information_revision import upstream
from scripts.scratch_transfer import registry


@dataclass(frozen=True)
class Source:
    folder: Path
    entry: dict
    path: Path
    ancestor: str | None
    prior: str
    completion: str

    def read(self, item: study.Job):
        """Check both predecessor services and their exact selected equations."""
        home = self.folder
        case = p.load(home / "case.json", self.entry["decision"])
        if (
            p.sha(home / "case.json") != self.entry["raw"]
            or case["registration"] != self.entry["entry"]
            or p.load(home / "start.json", case["registration"]) != item.start
            or case["inputs"] != item.inputs
            or case["completion"]["method"] != self.prior
            or archive_panel.release(home, case, item.name.split("/")[1])
            != {k: self.entry[k] for k in study.FIELDS}
        ):
            raise ValueError("Different prior registration, method or service")
        if self.ancestor is None:
            choice, raw, parent, completion, where = standalone(
                self.path,
                case["fit"],
                item.packet,
                item.inputs,
                self.prior,
                self.completion,
            )
            if (
                raw["summary"] != case["completion"]
                or raw["models"][old.PRIMARY] != case["models"][old.PRIMARY]
            ):
                raise ValueError("Different standalone service")
        else:
            start = p.load(self.path / "case.json", self.ancestor)
            if start["inputs"] != item.inputs or any(
                start["models"][k] != case["models"][k] for k in (old.PARENT, old.PRIOR)
            ):
                raise ValueError("Different earlier training models")
            completion = start["completion"]
            where = self.path
            parent = upstream.model(home, case, old.PARENT)
            choice = upstream.model(home, case, old.PRIMARY)
        if (
            p.digest(parent) != case["completion"]["original"]
            or p.digest(upstream.model(home, case, old.PRIOR))
            != case["completion"]["incumbent"]
            or choice != upstream.model(home, case, old.PRIMARY)
        ):
            raise ValueError("Changed inputs to the previous numerical pass")
        return parent, choice, completion, where


def standalone(folder, pin, packet, identity, prior_code, completion_code):
    """Load an authenticated chain created by guarded_completion.single."""
    lock = p.load(folder / "lock.json", pin)
    previous = folder / "previous"
    first = p.load(previous / "lock.json", lock["source"])
    for path, metadata, code in (
        (folder, lock, prior_code),
        (previous, first, completion_code),
    ):
        plan = p.load(path / "plan.json", metadata["plan"])
        if (
            p.digest(plan["method"]) != code
            or plan["inputs"] != identity
            or plan["packet"] != packet.name
        ):
            raise ValueError("Different method or input in standalone predecessor")
    archive = previous / "parent"
    top = p.load(archive / "lock.json", first["source"])
    parent = upstream.model(
        archive, p.load(archive / "case.json", top["case"]), "unchanged"
    )
    service = upstream.model(folder, lock, old.PRIMARY)
    cross = upstream.model(previous, first, old.PRIOR)
    if (
        lock["summary"]["method"] != prior_code
        or p.digest(parent) != lock["summary"]["original"]
        or p.digest(cross) != lock["summary"]["incumbent"]
    ):
        raise ValueError("Mismatched standalone lineage")
    return service, lock, parent, first["completion"], previous / "training"


def roster(public, prior_root, earlier, pin, code):
    """Join using sealed provenance. No new or historical request curves are read."""
    if not registry.HEX.fullmatch(pin):
        raise ValueError("Invalid upstream digest")
    lock = p.load(prior_root / "training/lock.json", pin)
    plan = p.load(prior_root / "plan.json", lock["plan"])
    packets = registry.cases(public, lock["manifest"])
    reps = plan["repetitions"]
    names = {f"{system}/s{i}" for i in reps for system in packets}
    if (
        not reps
        or lock["method"] != code["inherited"]
        or p.digest(plan["method"]) != lock["method"]
        or plan["method"]["inherited"] != code["completion"]
        or plan["manifest"] != lock["manifest"]
        or set(lock["jobs"]) != names
        or set(plan["assignments"]) != names
        or lock["arms"] != archive_panel.labels(reps)
        or plan["packets"] != {k: study.assignment(v) for k, v in packets.items()}
    ):
        raise ValueError("Incomplete prior roster or unexpected version")
    completed = None
    if "training" in plan:
        completed = p.load(earlier / "training/lock.json", plan["training"])
        if (
            set(completed["jobs"]) != names
            or completed["method"] != code["completion"]
            or completed["manifest"] != lock["manifest"]
        ):
            raise ValueError("Foreign completion archive")
    jobs = []
    assignments = {}
    for k in sorted(names):
        item = packets[k.split("/")[0]]
        packet, request = registry.public_paths(public, item)
        ident = registry.packet_identity(public, item)
        a = plan["assignments"][k]
        if a["input"] != ident or a["packet"] != packet.name:
            raise ValueError("Public packet changed")
        prior = lock["jobs"][k]
        start = {"assignment": k, "plan": lock["plan"]}
        if completed:
            ancestor = completed["jobs"][k]["decision"]
            if a["older"] != ancestor:
                raise ValueError("Mismatched completion case")
            folder = earlier / "jobs" / k
            start.update(input=ident, prior=ancestor)
        else:
            ancestor = None
            folder = earlier / k
            start.update(inputs=ident)
        home = prior_root / "jobs" / k
        src = Source(
            home, prior, folder, ancestor, code["inherited"], code["completion"]
        )
        jobs.append((study.Job(k, packet, request, ident, home, prior, start), src))
        assignments[k] = {
            "packet": packet.name,
            "input": ident,
            "older": prior["decision"],
        }
    return jobs, {
        "method": code,
        "manifest": lock["manifest"],
        "training": pin,
        "repetitions": reps,
        "packets": plan["packets"],
        "assignments": assignments,
    }
