"""Register common inputs and predeclare all initial sketch plans before acquisition."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.discovery_llm import questions
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import runner
from scripts.model_discovery import inputs

from . import batch

DOC = ids.PROJECT / "docs/PHASE_C_MATCHED_FUNCTION_PLAN.md"
METHOD = "7da3955a4667d609b41c897ac7d702586c639d24"
HISTORY = "43a937157f05591bfbeaa2defe2b193a8cc79f07441c663ba6ca8a2ef4966f7c"


def profiles():
    """Return the same three numbered repetitions for every provider profile."""
    return itertools.product(p.MODELS, p.SPEC["repetitions"])


def files(history: Path, name: str) -> tuple[Path, Path]:
    return (
        history / "entry/inputs" / name,
        history / "entry/requests/algorithm" / (name + ".json"),
    )


def packets(history: Path) -> dict:
    """Authenticate the four public files, supplied reading and archived parents."""
    lock = ids.read(history / "training/lock.json", HISTORY)
    manifest = ids.read(history / "entry/manifest.json", lock["manifest"])
    cases = manifest["cases"]
    if not cases or cases.keys() != lock["cases"]["algorithm"].keys():
        raise ValueError("Changed training roster")
    records = {}
    for name, item in sorted(cases.items()):
        packet, request = files(history, name)
        expected = item["conditions"]["algorithm"]
        if (
            inputs.fingerprint(packet, request) != expected
            or p.read(request)["sketches"]
        ):
            raise ValueError("Mismatched or nonempty public request")
        records[name] = {
            "inputs": expected,
            "ancestor": lock["cases"]["algorithm"][name],
        }
    return records


def register(history: Path, root: Path) -> dict:
    """Make a complete language-only transfer directory with a separate local pin."""
    entries = packets(history)
    study = {
        "method": METHOD,
        "code": runner.sources(),
        "plan": ids.sha(DOC),
        "client": ids.sha(Path(__file__)),
        "settings": p.SETTINGS_SHA,
        "history": HISTORY,
        "entries": entries,
        "graph_feedback": False,
    }
    tag = ids.write(root / "enrollment.json", study)[ids.DIGEST]
    jobmap = {}
    folder = root / "transfers" / "initial"
    for name in entries:
        brief = questions.public(files(history, name)[0])
        for model, i in profiles():
            label = f"{name}/{model}/s{i}"
            jobmap[label] = batch.put(
                folder, questions.invitation(brief, p.profile(model, i))
            )
    manifest = batch.seal(folder, tag, jobmap)
    return {
        "study": tag,
        "bundle": manifest,
        "tasks": len(jobmap),
        "requests": len(jobmap) * len(p.SPEC["slots"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(p.encode(register(args.history, args.root)).decode())


if __name__ == "__main__":
    main()
