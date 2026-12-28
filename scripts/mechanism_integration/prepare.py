"""Prepare a public-only construction panel. No previous fits or sensor outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import questions
from scripts.flow_verifier import corpus
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.independent_verifier import fit_panel, requirements, sources, training
from scripts.model_discovery import inputs
from scripts.verification_feedback import portable, revise

SKETCHES = "ef73c06c507973200ae009ef584d68665b4079a512a8b66569f1169b1ee06f6e"
CONDITIONS = ("hybrid", "algorithm")
PLAN = ids.PROJECT / "docs/PHASE_C_MECHANISM_INTEGRATION_PLAN.md"


def selected(row: dict, tier: str) -> bool:
    return (
        row["law"] == "canonical"
        and row["tier"] == tier
        and row["naming"] == "named"
        and row["stride"] == 1
        and row["percent"] == 0
        and row["replicate"] == 0
        and row["primary"]
    )


def readings(folder: Path) -> dict:
    src = sources.verified(folder / "programs.json", corpus.SUPPLIED)
    obj = read_json(src)
    ids.exact(obj, {"version", "programs"})
    if obj["version"] != 1:
        raise ValueError("Unknown reading")
    return obj["programs"]


def paths(root: Path, token: str, condition: str) -> tuple[Path, Path]:
    return root / "inputs" / token, root / "requests" / condition / (token + ".json")


def stage(
    root: Path, public: Path, reading: Path, cache: Path, verify: bool = False
) -> str:
    panel = fit_panel.design(public)
    interpretations = readings(reading)
    offers = ids.read(cache / "proposals.json", SKETCHES)["records"]
    entries = {}
    systems = set()
    with _lock(root):
        for token, row in sorted(panel.items()):
            if not selected(row, "hard"):
                continue
            packet = public / "packets" / token
            if inputs.files(packet) != row["files"] or row["system"] in systems:
                raise ValueError("Changed or duplicated public system")
            t = training.receive(packet)
            if len(t.rows) != 16:
                raise ValueError("Different event budget")
            code = requirements.prompt_hash(t.brief)[:16]
            sketches = [
                {"seed": r["seed"], "request": r["request"], "answer": r.get("answer")}
                for r in offers[code]
                if r["seed"] in questions.SKETCHES
            ]
            if len(sketches) != len(questions.SKETCHES):
                raise ValueError("Incomplete public proposal log")
            conditions = {}
            for mode in CONDITIONS:
                src, req = paths(root, token, mode)
                for f in training.FILES:
                    portable.store(src / f, (packet / f).read_bytes(), verify)
                data = {
                    "packet": token,
                    "version": 1,
                    "reading": interpretations[code],
                    "limits": [],
                    "sketches": sketches if mode == "hybrid" else [],
                }
                portable.store(
                    req,
                    json.dumps(data, sort_keys=True, allow_nan=False).encode(),
                    verify,
                )
                conditions[mode] = inputs.load(src, req).identity
                if conditions[mode]["training"] != row["files"]:
                    raise ValueError("Changed training receipt")
            entries[token] = {
                "system": row["system"],
                "prompt": code,
                "conditions": conditions,
            }
            systems.add(row["system"])
        if len(systems) != 9:
            raise ValueError("Incorrect development roster")
        return revise.record(
            root,
            "manifest",
            {
                "design": fit_panel.DESIGN,
                "interpretations": corpus.SUPPLIED,
                "proposals": SKETCHES,
                "study": ids.sha(PLAN),
                "cases": entries,
                "source": ids.sha(Path(__file__)),
            },
            verify,
        )


def roster(root: Path, pin: str) -> dict:
    obj = ids.read(root / "manifest.json", pin)
    if obj["study"] != ids.sha(PLAN) or obj["source"] != ids.sha(Path(__file__)):
        raise ValueError("Different study")
    for token, entry in obj["cases"].items():
        for mode in CONDITIONS:
            if entry["conditions"][mode] != inputs.fingerprint(
                *paths(root, token, mode)
            ):
                raise ValueError("Different discovery inputs")
    return obj["cases"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "public", "reading", "cache"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--verify", action="store_true")
    print(stage(**vars(cli.parse_args())))
