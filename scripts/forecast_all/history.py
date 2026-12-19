"""Verify every original optimizer stage before continuing a declined graph."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.orion_signed import joint

from . import graph

Stages = list[tuple[str, dict]]
Saved = list[tuple[dict, Stages]]


def _stage(path: Path, expected: str, upstream: str) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing recorded fit stage {path.name}")
    wrapper = sealed_read(path)
    if wrapper["upstream"] != upstream:
        raise ValueError(f"Incorrect upstream receipt for {path.name}")
    stage = wrapper["result"]
    if content_hash(stage) != expected:
        raise ValueError(f"Changed fit stage {path.name}")
    return stage


def signed_stages(root: Path, label: str, candidate: dict, key: str) -> Stages:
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
    primary = _stage(root / label / "primary.json", candidate["receipts"][0], key)
    out = [("primary", primary)]
    if n == 2:
        retry = _stage(
            root / label / "retry.json",
            candidate["receipts"][1],
            content_hash([key, primary]),
        )
        out.append(("retry", retry))
    return out


def protected_stages(root: Path, label: str, parent: dict, key: str) -> Stages:
    """A recorded refusal of a retry is also evidence and must be present."""
    if parent["id"] != label:
        raise ValueError("Inconsistent protected history")
    initial = _stage(root / "fits" / (label + ".json"), parent["original_sha256"], key)
    retry = _stage(
        root / "recovery" / (label + ".json"),
        parent["recovery_sha256"],
        content_hash([key, initial]),
    )
    return [("primary", initial)] + [
        (k, retry[k]) for k in ("result", "declined_result") if retry.get(k)
    ]


def _protected(
    root: Path, choice: dict, plan: dict, specs: list[dict], rows: list[dict]
) -> Saved:
    base = sealed_read(root.parent / "baseline.json")
    decision = sealed_read(root / "decision.json")
    intake = sealed_read(root / "intake.json")
    inner = sealed_read(root / "plan.json")
    menu = sealed_read(root / "menu.json")
    roster = sealed_read(root / "roster.json")
    pin = content_hash([intake["artifact_sha256"], roster["result"]])
    if (
        roster["upstream"] != intake["artifact_sha256"]
        or menu["roster"] != pin
        or menu["artifact_sha256"] != decision["menu"]
        or menu["parents"] != [b["parent"] for b in decision["branches"]]
        or choice["baseline"]["receipt"] != base["artifact_sha256"]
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
        key = content_hash(
            [pin, label, intake["contract"], spec, rows, inner["policy"]]
        )
        out.append((spec, protected_stages(root, label, parent, key)))
        # These trials are not competing parents. Verify them without admitting them.
        options = _stage(
            root / "menus" / f"{label}.json",
            menu["menus"][label],
            content_hash([pin, parent]),
        )
        for j, (trial, edit) in enumerate(
            zip(branch["trials"], options["proposals"], strict=True)
        ):
            name = f"{label}-r{j:02d}"
            if trial["spec_sha256"] != content_hash(edit["spec"]):
                raise ValueError("Unverified trial")
            k = content_hash(
                [
                    decision["menu"],
                    name,
                    intake["contract"],
                    edit["spec"],
                    rows,
                    inner["policy"],
                ]
            )
            protected_stages(root, name, trial, k)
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
        intake = sealed_read(root / "intake.json")
        request = joint.joint_construction.requests(c, rows, intake["screen"])
        roster = sealed_read(root / "roster.json")
        if roster["upstream"] != content_hash([choice["plan"], request]):
            raise ValueError("Different signed roster")
        out = []
        for i, (spec, candidate) in enumerate(
            zip(specs, choice["candidates"], strict=True)
        ):
            label = f"p{i:02d}"
            key = content_hash([choice["plan"], request, roster["result"], label])
            out.append((spec, signed_stages(root, label, candidate, key)))
        return out
    if plan["fold_sha256"] != content_hash(rows) or plan[
        "prompt_sha256"
    ] != content_hash(prompt):
        raise ValueError("Different protected training data")
    return _protected(root, choice, plan, specs, rows)
