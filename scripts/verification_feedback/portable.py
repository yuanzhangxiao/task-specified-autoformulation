"""Export one fitted parent per task and compare standalone feedback to the study.

Only the four public input files and a plain revision request go to the client.
The client can run scripts.verification_feedback.revise without this module or
any historical experiment files. It sees no answer or initial grade.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.flow_verifier import corpus, public
from scripts.formal_evaluation import identity as ids

from . import choices, experiment, panels, priority, revise

FILES = frozenset(
    {"train.json", "task.json", "observation.json", "proposer_prompt.txt"}
)


def request(p: dict) -> dict:
    """Send only the mathematical record and the original interpretation."""
    token = p["token"]
    row = public.fitted(p["fits"][p["selection"]])
    req = {
        "version": 1,
        "packet": token,
        "reading": p["reading"],
        "limits": [],
        "trials": {"candidate": row},
    }
    public.check(req, token)
    return req


def store(path: Path, data: bytes, verify: bool = False) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Linked destination")
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError("Modified public input")
        return
    if verify:
        raise ValueError("Missing public input")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    if partial.is_symlink():
        raise ValueError("Linked staging path")
    partial.write_bytes(data)
    partial.replace(path)


def export(root: Path, pin: str, panel: str, dest: Path, verify=False) -> str:
    cases = {}
    for k, info in sorted(panels.roster(root / "enroll", pin).items()):
        if k.split("/")[0] != panel:
            continue
        p = panels.read(root / "enroll", k, info)
        token = p["token"]
        source = root.parent / corpus.PREVIOUS / "packets" / token
        if set(p["files"]) != FILES or token in cases:
            raise ValueError("Unexpected packet")
        folder = dest / "inputs" / token
        for name, sha in sorted(p["files"].items()):
            if ids.sha(source / name) != sha:
                raise ValueError("Changed source packet")
            store(folder / name, (source / name).read_bytes(), verify)
            if ids.sha(folder / name) != sha:
                raise ValueError("Changed packet in transit")
        req = request(p)
        path = dest / "requests" / (token + ".json")
        store(path, json.dumps(req, sort_keys=True, allow_nan=False).encode(), verify)
        cases[token] = {"files": p["files"], "request": ids.sha(path)}
    if not cases:
        raise ValueError("No public parents")
    return ids.write(
        dest / "index.json", {"enrollment": pin, "panel": panel, "cases": cases}
    )[ids.DIGEST]


def compare_slots(dest: Path, expected: dict, charged: int) -> None:
    """The two protocols have different cache namespaces and the same mathematics."""
    parts = {}
    for i in range(priority.WAVES if expected else 0):
        wave = sealed_read(dest / f"round-{i}.json")["records"]
        if parts.keys() & wave.keys():
            raise ValueError("Repeated slot")
        parts.update(wave)
    if charged != len(expected) or parts.keys() != expected.keys():
        raise ValueError("Different standalone budget")
    for key, old in expected.items():
        for field in ("option", "assessment", "result", "diagnostic", "change"):
            if parts[key][field] != old[field]:
                raise ValueError(f"Different standalone {field}")


def compare(root: Path, fit: str, dest: Path, pin: str) -> str:
    """Check decisions at the single-parent boundary, and record full-pool effects."""
    index, parents, _ = experiment.read(root, fit)
    data = ids.read(dest / "index.json", pin)
    panel = data["panel"]
    if parents != panels.roster(root / "enroll", data["enrollment"]):
        raise ValueError("Different parents")
    if export(root, data["enrollment"], panel, dest, verify=True) != pin:
        raise ValueError("Different export")
    rows = {}
    for token in data["cases"]:
        k = panel + "/" + token
        p = panels.read(root / "enroll", k, parents[k])
        path = dest / "results" / token
        result = revise.run(
            dest / "inputs" / token,
            dest / "requests" / (token + ".json"),
            path,
            method="feedback",
            verify=True,
        )
        name = p["selection"]
        if result["before"] != p["rows"][name] or result["covered"] != p["covered"]:
            raise ValueError("Different independent assessment")
        slots = {}
        selected = p["refined"]
        if name in index["pools"][k]:
            slots, _ = choices.trials(root, index, p, name, "feedback")
            selected = choices.merge(p, name, slots)
        compare_slots(path, slots, result["charged"])
        wanted = selected["complete"]["primary"]["key"]
        _, trial = choices.extract(p, slots, wanted)
        matched = result["selected"][result["forecast"]]["fit"] == trial
        rows[token] = {
            "action": result["action"],
            "starts": len(slots),
            "same_forecast_as_full_pool": matched,
            "receipt": result[ids.DIGEST],
        }
    return ids.write(
        dest / "comparison.json",
        {
            "study": fit,
            "public": pin,
            "records": rows,
            "source": ids.sha(Path(__file__)),
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "compare"))
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("receipt")
    parser.add_argument("--panel", choices=panels.PANELS, default="joint")
    parser.add_argument("--public")
    a = parser.parse_args()
    if bool(a.public) != (a.mode == "compare"):
        parser.error("Supply the public receipt only when comparing")
    with _lock(a.dest):
        if a.mode == "export":
            print(export(a.root, a.receipt, a.panel, a.dest))
        else:
            print(compare(a.root, a.receipt, a.dest, a.public))
