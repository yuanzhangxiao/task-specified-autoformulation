"""Verify every original optimizer stage before continuing a declined graph."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.orion_signed import joint

from . import graph

Stages = list[tuple[str, dict]]
Saved = list[tuple[dict, Stages]]


def _stage(path: Path, expected: str) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing recorded fit stage {path.name}")
    stage = sealed_read(path)["result"]
    if content_hash(stage) != expected:
        raise ValueError(f"Changed fit stage {path.name}")
    return stage


def signed_stages(root: Path, label: str, candidate: dict) -> Stages:
    """Only a signed one-stage record permits the absence of a retry."""
    n = candidate["stages"]
    if (
        candidate["id"] != label
        or type(n) is not int
        or n not in (1, 2)
        or len(candidate["receipts"]) != n
    ):
        raise ValueError("Inconsistent signed history")
    if n == 1 and (root / label / "retry.json").exists():
        raise ValueError("Unexpected retry")
    return [
        (key, _stage(root / label / (key + ".json"), digest))
        for key, digest in zip(
            ("primary", "retry")[:n], candidate["receipts"], strict=True
        )
    ]


def protected_stages(root: Path, label: str, parent: dict) -> Stages:
    """A recorded refusal of a retry is also evidence and must be present."""
    if parent["id"] != label:
        raise ValueError("Inconsistent protected history")
    initial = _stage(root / "fits" / (label + ".json"), parent["original_sha256"])
    retry = _stage(root / "recovery" / (label + ".json"), parent["recovery_sha256"])
    return [("primary", initial)] + [
        (k, retry[k]) for k in ("result", "declined_result") if retry.get(k)
    ]


def _protected(root: Path, choice: dict, plan: dict, specs: list[dict]) -> Saved:
    base = sealed_read(root.parent / "baseline.json")
    decision = sealed_read(root / "decision.json")
    intake = sealed_read(root / "intake.json")
    inner = sealed_read(root / "plan.json")
    if (
        choice["baseline"]["receipt"] != base["artifact_sha256"]
        or base["plan"] != choice["plan"]
        or base["joint"] != decision["artifact_sha256"]
        or decision["intake"] != intake["artifact_sha256"]
        or decision["plan"] != intake["plan"]
        or decision["plan"] != inner["artifact_sha256"]
        or any(inner["input"][k] != plan[k] for k in ("fold_sha256", "prompt_sha256"))
        or not decision["training_only"]
        or decision["specification_changed"]
    ):
        raise ValueError("Inconsistent protected receipts")
    out = []
    for i, (spec, branch) in enumerate(zip(specs, decision["branches"], strict=True)):
        label = f"p{i:02d}"
        parent = branch["parent"]
        if parent["spec_sha256"] != content_hash(spec):
            raise ValueError("Unverified protected candidate")
        out.append((spec, protected_stages(root, label, parent)))
        # These trials are not competing parents. Verify them without admitting them.
        for j, trial in enumerate(branch["trials"]):
            protected_stages(root, f"{label}-r{j:02d}", trial)
    return out


def load(work: Path, frozen: dict, prompt: str, rows: list[dict]) -> Saved:
    """Bind replay to the original decision even on cached fits and prediction."""
    if frozen["route"] != "abstain":
        return []
    base, old = graph.first(work, frozen)
    if (
        old["engine"] not in ("protected", "signed")
        or old["reason"] != "no_eligible_fit"
    ):
        return []
    signed = old["engine"] == "signed"
    choice = sealed_read(base / "choice.json")
    plan = sealed_read(base / "plan.json")
    if (
        choice["artifact_sha256"] != old["choice"]["fit_receipt"]
        or choice["plan"] != plan["artifact_sha256"]
        or choice["reason"] != old["reason"]
        or not choice["training_only"]
    ):
        raise ValueError("Wrong fit receipt")
    _, c = joint.prose_reader.incumbent(prompt, rows)
    specs, root = graph.roster(base, signed, c)
    if signed:
        if (
            plan["public"] != content_hash([prompt, rows])
            or sealed_read(root / "intake.json")["plan"] != choice["plan"]
        ):
            raise ValueError("Wrong signed training data")
        return [
            (s, signed_stages(root, f"p{i:02d}", candidate))
            for i, (s, candidate) in enumerate(
                zip(specs, choice["candidates"], strict=True)
            )
        ]
    if plan["fold_sha256"] != content_hash(rows) or plan[
        "prompt_sha256"
    ] != content_hash(prompt):
        raise ValueError("Different protected training data")
    return _protected(root, choice, plan, specs)
