"""Match nonlinear fitting effort for a parent and one prescreened extension."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import screen_selective_edits as screen
from scripts.run_public_cstr_discovery import checkpoint


def _prepare(data: dict, rows: dict, hashes: list[str]) -> dict | None:
    """Recover only the predeclared winner. No runner-up after a failed refit."""
    edits = screen.neutral_edits.menu(data["packet"], data["choice"]["focus"])
    pick = screen.conditional_edits.choose(rows["probes"])
    if (
        hashes != [content_hash(e) for e in edits]
        or pick != rows["choice"]
        or [r["id"] for r in rows["probes"]] != [e["id"] for e in edits]
    ):
        raise ValueError("Different menu or winning edit")
    if pick["edit"] is None:
        return None
    return next(e for e in edits if e["id"] == pick["edit"])


def inputs(out: Path, label: str, entry: dict, arm: str, data: dict) -> tuple:
    """Use the same observations, focus, protections and per-start call ceiling."""
    if arm == "challenger":
        data = screen.extend(data, entry["edit"])
    elif arm != "control":
        raise ValueError("Unknown arm")
    return (
        out / label / arm,
        content_hash([entry["pin"], arm]),
        data["packet"],
        data["original"],
        data["evidence"],
        data["choice"],
        data["budget"],
    )


def review(args: tuple, shots: list) -> dict:
    return checkpoint(
        args[0],
        "review",
        content_hash([args[1], shots]),
        lambda: screen.extra._audit((*args, shots)),
    )


def run(source: Path, probes: Path, out: Path, workers: int) -> dict:
    parents = sealed_read(source / "parents.json")
    study = sealed_read(probes / "summary.json")
    if (
        study["parents"] != parents["artifact_sha256"]
        or study["code"] != screen.code()
        or study["training_only"] is not True
        or study["changes_decisions"] is not False
        or parents["records"].keys() != study["results"].keys()
    ):
        raise ValueError("Different training screen")
    plan = {
        "training_only": True,
        "changes_decisions": False,
        "parents": study["parents"],
        "protocol": "conditional-edit-refit-1",
        "screen": study["artifact_sha256"],
        "implementation": content_hash(Path(__file__).read_text()),
    }
    jobs = []
    results = {}
    with _lock(out), ProcessPoolExecutor(max_workers=workers) as pool:
        pin = sealed_write(out / "plan.json", plan)["artifact_sha256"]
        for label, digest in parents["records"].items():
            data = screen.packet_at(source, label, digest)
            scores = study["results"][label]
            for i, row in enumerate(scores["probes"]):
                probe = sealed_read(probes / label / f"probe-{i:03d}.json")["result"]
                if row["digest"] != content_hash(probe) or any(
                    probe[k] != v for k, v in row.items() if k != "digest"
                ):
                    raise ValueError("Changed edit evidence")
            edit = _prepare(data, scores, study["menus"][label])
            entry = results[label] = {
                "edit": edit,
                "pin": content_hash([pin, label, digest, edit]),
            }
            if edit is None:
                continue
            print(label, edit["id"], flush=True)
            for arm in ("challenger", "control"):
                args = inputs(out, label, entry, arm, data)
                tasks = [pool.submit(screen.extra._solve, (*args, i)) for i in (0, 1)]
                jobs.append((label, arm, args, tasks))
        for label, arm, args, tasks in jobs:
            shots = [t.result() for t in tasks]
            audited = review(args, shots)
            results[label][arm] = content_hash(audited)
            print(
                label,
                arm,
                audited["agreement"],
                [a.get("score") for a in audited["attempts"]],
                flush=True,
            )
        return sealed_write(out / "summary.json", plan | {"results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "probes", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    run(a.source, a.probes, a.out, a.workers)
