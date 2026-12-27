"""Bind an independent contract before exposing any fitted model to the grader."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from autoformalism.research.formal_task import Task
from scripts.effect_verifier import contract, language, pipeline
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import clauses

ROSTER = "87f4d1350eb6abf5382a734680c68204e23781a4f9ef685b8e75d611029da72a"
FILES = {"specs.json": "PROTOCOL.md", "other_specs.json": "SUPPLEMENT_PLAN.md"}


def prompt_hash(b: Brief) -> str:
    return hashlib.sha256(b.text.encode()).hexdigest()


def supplied(folder: Path, pin: str = ROSTER) -> dict:
    """Study adapter. The scorer below accepts no code, paths or benchmark IDs."""
    if ids.sha(folder / "roster.json") != pin:
        raise ValueError("Unknown public contract release")
    roster = json.loads((folder / "roster.json").read_bytes())
    out = {}
    if set(roster["files"]) != set(FILES):
        raise ValueError("Unexpected contract sources")
    for file, protocol in FILES.items():
        if ids.sha(folder / file) != roster["files"][file]:
            raise ValueError("Altered public reading")
        obj = json.loads((folder / file).read_bytes())
        if (
            obj["schema"] != "orion-independent-spec-v1"
            or ids.sha(folder / protocol) != obj["protocol_sha256"]
            or obj["language_sha256"]
            != {
                k: ids.sha(ids.PROJECT / k)
                for k in [
                    "scripts/effect_verifier/language.py",
                    "docs/PHASE_C_EFFECT_VERIFIER_LANGUAGE.md",
                ]
            }
        ):
            raise ValueError("Unknown specification language")
        for key, t in obj["tasks"].items():
            digest = t["prompt_sha256"]
            rec = roster["tasks"][key]
            if (
                key in out
                or digest[:16] != key
                or digest != rec["prompt_sha256"]
                or rec["spec_file"] != file
            ):
                raise ValueError("Unbound prompt")
            out[key] = t
    if out.keys() != roster["tasks"].keys():
        raise ValueError("Incomplete contract release")
    return out


def _answers(brief: Brief, code: str, raw: str, bullet: dict) -> list[dict]:
    if (
        bullet["source_line"] != raw
        or not raw.startswith(("- ", "* ", "• "))
        or bullet["statement"] != raw[2:].strip()
    ):
        raise ValueError("Incorrect requirement citation")
    # A supplied formal program needs linear work in its own size, even when
    # enumerating the set of possible LLM answers would exceed the prompt cap.
    answer = bullet["answer"]
    ids.exact(answer, {"items", "coverage"})
    if (
        answer["coverage"] not in ("incomplete", "complete")
        or not isinstance(answer["items"], list)
        or len(answer["items"]) > 12
    ):
        raise ValueError("Invalid statement program")
    seen = set()
    rows = []
    for item in answer["items"]:
        ids.exact(item, {"property", "quote", "role"})
        a = language.Atom.read(item["property"])
        quote = item["quote"]
        if (
            a in seen
            or a.source not in brief.keys
            or a.target not in brief.y
            or item["role"] not in language.ROLES
            or not isinstance(quote, str)
            or len(quote.strip()) < 3
            or quote not in bullet["statement"]
        ):
            raise ValueError(f"Ungrounded or duplicate property at {code}")
        seen.add(a)
        rows.append(
            asdict(a) | {"role": item["role"], "citation": code, "quote": item["quote"]}
        )
    return rows


def _compatible(checks: list[dict]) -> None:
    """Do not grade a conflict in the contract as a property of an equation."""
    yes = set().union(
        *(
            contract.consequences(contract.atom(r))
            for r in checks
            if r["role"] == "required"
        )
    )
    for row in checks:
        a = contract.atom(row)
        if row["role"] == "forbidden" and a in yes:
            raise ValueError("Incompatible modalities in supplied requirements")
        if (
            a in yes
            and a.kind in contract.OPPOSITES
            and language.Atom(a.source, a.target, contract.OPPOSITES[a.kind]) in yes
        ):
            raise ValueError("Opposite required responses")


def compile_scope(b: Brief, task: dict) -> dict:
    """Keep the full text gate distinct from the supplied executable projection."""
    if (
        b.keys != task["aliases"]
        or prompt_hash(b) != task["prompt_sha256"]
        or b.task != Task.model_validate(task["formal"])
    ):
        raise ValueError("Different public roles, prompt or route contract")
    anchors = clauses.statements(b)
    bullets = task["bullets"]
    if not anchors or anchors.keys() != bullets.keys():
        raise ValueError("Unaccounted mechanism statement")
    statements = []
    missing = []
    for code, text in sorted(anchors.items()):
        bullet = bullets[code]
        items = _answers(b, code, text, bullet)
        if bullet["answer"]["coverage"] != "complete" or bullet["unencoded"]:
            missing.append(code)
        statements.extend(items)
    if task["coverage"] != ("incomplete" if missing else "complete"):
        raise ValueError("Inconsistent text coverage")
    hard = [r for r in statements if r["role"] in contract.BINDING]
    _compatible(hard)
    scope = {
        "formal": [list(c) for c in b.clauses()],
        "inputs": list(b.required),
        "checks": hard,
        "readings": statements,
        "issues": [],
        "coverage": {"cited_all_bullets": not missing, "unbound": missing},
        "bullets": len(bullets),
        "binding_bullets": len({r["citation"] for r in hard}),
    }
    pipeline.bind(scope, b)
    return scope


def formal_only(b: Brief) -> dict:
    """The route baseline claims just the original channel and path requirements."""
    return {
        "formal": [list(c) for c in b.clauses()],
        "inputs": list(b.required),
        "checks": [],
        "readings": [],
        "issues": [],
        "coverage": {"cited_all_bullets": False, "unbound": []},
    }
