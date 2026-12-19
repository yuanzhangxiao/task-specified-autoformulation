"""Test the same intervention editor on the supplementary roster without issuing it."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import audit, design, measure, policy, strict, structure, width


def _challenge(
    root: Path, pin: str, model: dict, rows: list[dict], packet: str
) -> dict:
    """Repeat the bounded experiments with the same exact-preservation choice."""
    experiment = policy.experiment(root, pin, model, rows)
    signal = experiment["diagnostic"]
    primary = signal["primary"]
    result = {"diagnostic": signal, "status": "no_clean_reversal"}
    if not primary:
        return result
    ref, curves = audit.baseline(model, rows)
    if measure.priorities(ref)[0] != primary:
        raise ValueError("Wrong response before the private fit")
    ref["curves"] = list(curves.values())
    permitted = structure.isolated(model, rows, primary["target"])
    fits = []
    if permitted:
        for slot in range(design.SLOTS):
            trial = locks.stage(
                root,
                f"isolated-{slot}",
                pin,
                lambda i=slot: strict.refit(model, rows, ref, primary, permitted, i),
            )
            if trial["slot"] != slot:
                raise ValueError("Private solver slot changed")
            fits.append(trial)
    common = {"public": packet, "parent": model["artifact_sha256"]}
    options = strict.compare(
        model,
        common | {"experiment": experiment},
        common | {"attempts": fits, "primary": primary},
    )
    choice = options["strict"]
    return result | {
        "status": "experimental_repair" if choice else "unresolved_response",
        "choice": choice,
        "permitted": permitted,
        "candidates": {k: q["id"] if q else None for k, q in options.items()},
    }


def _check(folder: Path, pin: str, batch: Path, packet: Path, attempt: dict) -> dict:
    text, rows = release.packet(packet)
    entry = attempt["initial"]
    if content_hash([text, rows]) != entry["public"]:
        raise ValueError("Different public packet")
    if attempt["route"] == "abstain":
        return {"status": "no_eligible_parent"}
    item = sealed_read(batch / "candidate.json")
    if (
        not attempt["review"]
        or attempt["review"]["verdict"] != "pass"
        or item["artifact_sha256"] != attempt["review"]["candidate"]
        or item["route"] != attempt["route"]
        or item["public"] != entry["public"]
        or item["plan"] != attempt["plan"]
        or item["engine"] != entry["engine"]
        or item["parent"] != entry["parent"]
    ):
        raise ValueError("Unbound additional fit")
    result = _challenge(folder, pin, item["model"], rows, item["public"])
    selected = result.get("choice")
    if selected:
        meta = entry | {"route": item["route"], "parent": item["artifact_sha256"]}
        independent = width.review(folder / "check", selected["model"], meta, rows, pin)
        if independent["verdict"] != "pass":
            result.update(status="failed_review", choice=None)
        result["independent"] = independent
    return result


def run(root: Path, batch: Path, packets: list[Path]) -> dict:
    lock = sealed_read(batch / "locked.json")
    earlier = sealed_read(batch / "plan.json")
    paths = {p.name: p for p in packets}
    required = {k for k, v in lock["packets"].items() if v["retry"]}
    if (
        len(paths) != len(packets)
        or set(paths) != set(lock["packets"])
        or lock["plan"] != earlier["artifact_sha256"]
        or earlier["config"] != lock["packets"]
        or set(lock["extra"]) != required
        or earlier["code"] != width.identity()
    ):
        raise ValueError("Incomplete or mismatched retry batch")
    with _lock(root):
        code = {
            "response": strict.implementation(),
            "entry": content_hash(Path(__file__).read_text()),
        }
        pin = locks.pin(root, {"batch": lock["artifact_sha256"]}, code)
        results = {}
        for name, digest in sorted(lock["extra"].items()):
            attempt = sealed_read(batch / name / "result.json")
            if (
                attempt["plan"] != lock["plan"]
                or attempt["artifact_sha256"] != digest
                or attempt["initial"] != lock["packets"][name]
            ):
                raise ValueError("Mismatched retry receipt")
            with _lock(root / name):
                detail = _check(root / name, pin, batch / name, paths[name], attempt)
                saved = sealed_write(
                    root / name / "result.json",
                    locks.plain({"plan": pin, "fit": digest, **detail}),
                )
                print(name, detail["status"], flush=True)
                choice = detail.get("choice")
                results[name] = {
                    "report": saved["artifact_sha256"],
                    "engine": attempt["initial"]["engine"],
                    "ranked_indices": attempt["roster"]["indices"],
                    "route": attempt["route"],
                    "reason": attempt["reason"],
                    "stage": attempt["stage"],
                    "status": detail["status"],
                    "before": detail.get("diagnostic"),
                    "after": choice["audit"] if choice else None,
                    "choice": choice["id"] if choice else None,
                    "work": attempt["work"],
                }
        return sealed_write(
            root / "summary.json",
            locks.plain(
                {
                    "plan": pin,
                    "full_tasks": len(paths),
                    "results": results,
                    "training_only": True,
                    "scope": "Additional search. Original decisions unchanged.",
                }
            ),
        )


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "batch"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("packets", type=Path, nargs="+")
    print(run(**vars(parser.parse_args(args)))["artifact_sha256"])


if __name__ == "__main__":
    main()
