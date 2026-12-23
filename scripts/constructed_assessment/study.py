"""Two immutable stages. The external custodian keeps responses and truth sealed."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage

from . import task, trial


@dataclass(frozen=True)
class Panel:
    protocol: str
    manifest: str
    count: int


BLIND = Panel(
    "d783aff2ae36c1872c886f73bded84268fc0a2682c6faacf3e0baa20b8f0eb64",
    "aa89841d6c3bd4749a293ec91761dd1074840ad1a7091b3ca37eda133bb86294",
    288,
)


def public(folder: Path, panel: Panel) -> tuple[dict, dict]:
    """Check roster and all public files. Never enumerate private files."""
    reg = storage.read(folder / "protocol.json", panel.protocol)
    members = storage.read(folder / "manifest.json", panel.manifest)
    if (
        reg.get("version") != "orion-constructed-1"
        or reg.get("manifest") != panel.manifest
        or reg.get("count") != panel.count
        or not isinstance(members, dict)
        or len(members) != panel.count
        or not members
    ):
        raise ValueError("Inconsistent cohort")
    base = folder / "public"
    if base.is_symlink() or set(base.glob("*.json")) != {
        base / (key + ".json") for key in members
    }:
        raise ValueError("Incomplete public directory")
    for key, digest in members.items():
        if (
            not re.fullmatch("[a-f0-9]{24}", key)
            or ids.sha(base / (key + ".json")) != digest
        ):
            raise ValueError("Public packet mismatch")
    return reg, members


def bind(root: Path, panel: Panel, cfg: dict) -> str:
    """Pin the constructor and all decision code before responses are visible."""
    here = Path(__file__).resolve().parent

    def sources(base, names):
        return {name: ids.sha(base / (name + ".py")) for name in names.split()}

    implementation = {
        "bridge": sources(
            here,
            "__init__ __main__ task models construction contrasts review trial study",
        ),
        "ordered": sources(
            storage.HERE,
            "__init__ assessment bank exchange geometry ordered "
            "predictive storage transfer",
        ),
        "graph": locks.revision(
            "basis",
            "bayes",
            "construct",
            "contrasts",
            "evidence",
            "language",
            "portable",
            "rank",
            "release",
            "search",
            "topology",
        ),
        "identity": ids.sha(Path(ids.__file__)),
        "preregistration": task.PLAN_DIGEST,
        "settings": task.DIGEST,
    }
    return locks.pin(
        root,
        {"settings": cfg, "protocol": panel.protocol, "manifest": panel.manifest},
        implementation,
    )


def _packet(args):
    path, digest, cfg, root, parent, stage, y, receipt = args
    key = path.stem

    def run():
        # Only the verified public file is handed to model construction. Recreate
        # the entire A law and check its equality before decoding B measurements.
        case = task.prepare(storage.read(path, digest), cfg)
        bank = trial.issue(case, cfg)
        if stage == "issued":
            return bank.record
        if content_hash(bank.record) != receipt:
            raise ValueError("Constructed laws differ from the locked forecasts")
        b = case.outcome(y)
        return trial.evaluate(case, bank, b, cfg)

    plan = content_hash([parent, key, digest])
    row = locks.stage(root / stage, key, plan, run)
    return key, row


def bank_record(
    root: Path, plan: str, members: dict, issued: str | None = None
) -> dict:
    """The bank commits each design, equation, distribution and method by content."""
    roster = {}
    for key, digest in members.items():
        path = root / "issued" / (key + ".json")
        row = locks.stage(
            root / "issued", key, content_hash([plan, key, digest]), _missing
        )
        roster[key] = {"file": ids.sha(path), "value": content_hash(row)}
    lock = {"plan": plan, "plan_file": ids.sha(root / "plan.json"), "rows": roster}
    path = root / "bank.json"
    if issued is None:
        ids.write(path, lock)
    else:
        saved = storage.read(path, issued)
        if ids.check(saved, content_hash(lock)) != {
            **lock,
            ids.DIGEST: content_hash(lock),
        }:
            raise ValueError("Inconsistent bank receipt")
    return lock


def _missing() -> dict:
    raise ValueError("Incomplete forecast roster")


def released(folder, reg, members, panel, issued, release):
    """No assessment until a custodian receipt binds the entire bank to B."""
    receipt = storage.read(folder / "b-release.json", release)
    expected = {
        "protocol": panel.protocol,
        "manifest": panel.manifest,
        "count": panel.count,
        "b": reg["b"],
        "bank": issued,
    }
    if receipt != expected:
        raise ValueError("B release is for a different bank, protocol or panel")
    b = storage.read(folder / "b.json", reg["b"])
    ids.exact(b, set(members))
    for value in b.values():
        ids.exact(value, {"y"})
    return b


def run(
    stage: str,
    folder: Path,
    root: Path,
    workers: int = 1,
    issued: str | None = None,
    release: str | None = None,
    *,
    panel: Panel = BLIND,
) -> dict:
    """Only the complete A stage and one B submission have an external interface."""
    if stage not in ("issue", "assess") or (bool(issued), bool(release)) != (
        (stage == "assess",) * 2
    ):
        raise ValueError("Supply both external locks only for assessment")
    if root.resolve().is_relative_to(
        folder.resolve()
    ) or folder.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use separate custody and analysis directories")
    reg, members = public(folder, panel)
    cfg = task.settings()
    with _lock(root):
        plan = bind(root, panel, cfg)
        if issued:
            before = bank_record(root, plan, members, issued)["rows"]
            b = released(folder, reg, members, panel, issued, release)
            parent = ids.write(
                root / "assessment-plan.json",
                {"bank": issued, "release": release, "plan": plan, "b": reg["b"]},
            )[ids.DIGEST]
        else:
            before, b, parent = {}, {}, plan
        jobs = [
            (
                folder / "public" / (key + ".json"),
                members[key],
                cfg,
                root,
                parent,
                "assessed" if issued else "issued",
                b.get(key),
                before.get(key, {}).get("value"),
            )
            for key in sorted(members)
        ]
        rows = dict(storage.parallel(_packet, jobs, workers))
        if set(rows) != set(members):
            raise ValueError("Incomplete stage")
        if not issued:
            bank_record(root, plan, members)
            return {
                "bank": ids.sha(root / "bank.json"),
                "plan": plan,
                "count": len(rows),
            }
        submission = {
            "methods": {
                name: {k: v["submission"][name] for k, v in rows.items()}
                for name in cfg["methods"]
            }
        }
        raw = storage.export(root / "submission.json", submission)
        details = ids.write(
            root / "assessed.json",
            {
                "submission": raw,
                "parent": parent,
                "rows": {k: ids.sha(root / "assessed" / (k + ".json")) for k in rows},
            },
        )
        return {
            "submission": raw,
            "count": len(rows),
            "methods": len(cfg["methods"]),
            "assessed": details[ids.DIGEST],
        }
