"""Add a numerical product to a scientific report, without altering that report."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, precision, release, research

from . import graph, history, prepare, recover, reference


def identity() -> dict:
    """Pin the old decision, the numerical reference and the graph continuation."""
    here = Path(__file__)
    return {
        "version": "separate-forecasts-3",
        "registered": prepare.identity(),
        "numerical": {
            p.name: content_hash(p.read_text())
            for p in (
                here,
                here.with_name("__init__.py"),
                Path(graph.__file__),
                Path(history.__file__),
                Path(reference.__file__),
                Path(recover.__file__),
            )
        },
    }


def _reference(scope: dict, rows: list[dict]) -> dict:
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return {"model": reference.fit(scope, rows)}
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"model": None, "failure": str(exc)}


def preference(old: dict, continuation: dict, ref: dict) -> list[str]:
    """Fix a forecast order before any request or omitted outcomes."""
    order = []
    if old["registered_route"] != "abstain":
        if old["choice"]:
            order.append("protected_revision")
        order.append("original")
    elif continuation["selected"]:
        chosen = continuation["selected"]["terminal"].split("/")
        if chosen[1] == "additional":
            order.append("additional_fit")
        else:
            order.append(
                "refined_checkpoint" if chosen[2].startswith("raw") else "saved_fit"
            )
    if ref["model"] is not None:
        order.append("response_reference")
    return [*order, "persistence"]


def extend(root: Path, work: Path, expected: str | None = None) -> dict:
    """Read only the frozen fitting subset. Store both products with distinct labels."""
    with _lock(root):
        text, rows, original, report = prepare.source(work, expected)
        code = identity()
        config = {"parent": original["artifact_sha256"], "public": report["public"]}
        pin = locks.pin(root, config, code)
        frozen = sealed_read(work / "study/basis/public/fit/export.json")
        if frozen["artifact_sha256"] != original["parent"]:
            raise ValueError("Frozen decision changed")
        saved = history.load(work, frozen, text, rows)
        scope = reference.roles(text, rows)
        ref = locks.stage(root, "reference", pin, lambda: _reference(scope, rows))
        diagnostic = locks.stage(
            root,
            "continuation",
            pin,
            lambda: recover.continue_fit(root, work, text, rows, frozen, pin, saved),
        )
        events = [inputs(r) for r in rows]
        if identity() != code or content_hash([text, rows]) != config["public"]:
            raise ValueError("Inputs or algorithm changed during fitting")
        return sealed_write(
            root / "recommendation.json",
            locks.plain(
                {
                    "plan": pin,
                    **config,
                    "training_only": True,
                    "scientific_report": report["artifact_sha256"],
                    "scientific_review": report["scientific_review"],
                    "original_action": report["action"],
                    "original_route": report["route"],
                    "original_reason": report["reason"],
                    "graph_repair": original["action"],
                    "order": preference(original, diagnostic, ref),
                    "layout": {
                        k: sorted(v) for k, v in events[0].items() if k != "time"
                    },
                    "design": report["design"] or research._space(rows),
                    "coverage": report["coverage"] or precision.monitor(events),
                    "channel_scope": scope,
                    "continuation": diagnostic,
                    "reference": ref,
                    "scope": (
                        "A numerical forecast does not modify the interpretation, "
                        "scientific review or scope of the original report."
                    ),
                }
            ),
        )


def one(root: Path, public: Path) -> dict:
    """Self-contained experimental fitting entry point for a new public packet."""
    public = public.resolve(strict=True)
    if root.resolve().is_relative_to(public) or public.is_relative_to(root.resolve()):
        raise ValueError("Keep output separate from the public source")
    prompt, rows = release.packet(public)
    base = root / "base"
    # A completed original experiment must not silently rerun a missing stage.
    if (base / "study/result.json").exists():
        text, stored, _, _ = prepare.source(base)
        if content_hash([text, stored]) != content_hash([prompt, rows]):
            raise ValueError("Public packet changed on resume")
        frozen = sealed_read(base / "study/basis/public/fit/export.json")
        history.load(base, frozen, text, stored)
    receipt = prepare.fit_one(base, prompt, rows)
    return extend(root / "numerical", base, receipt["artifact_sha256"])


def _run(root: Path, base: Path, key: str, digest: str) -> tuple:
    data = extend(root / key, base / key, digest)
    return key, data["artifact_sha256"], data["order"][0]


def panel(root: Path, base: Path, paths: list[Path], workers: int = 1) -> dict:
    """Assemble a new locked roster before exposing any omitted event designs."""
    if workers < 1:
        raise ValueError("Positive worker count required")
    with _lock(root):
        parents = prepare.check(base, paths)
        ids = {}
        code = identity()
        pin = locks.pin(root, {"source": parents["artifact_sha256"]}, code)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            jobs = [
                executor.submit(_run, root, base, k, d)
                for k, d in sorted(parents["records"].items())
            ]
            for i, job in enumerate(as_completed(jobs), 1):
                k, d, method = job.result()
                ids[k] = d
                print(f"{i}/{len(jobs)} {k} {method}", flush=True)
        if identity() != code or prepare.check(base, paths) != parents:
            raise ValueError("Different numerical procedure or parents")
        return sealed_write(root / "decisions.json", {"plan": pin, "records": ids})


def verify(root: Path, base: Path, paths: list[Path]) -> dict:
    """Bind the same complete panel, including each original abstention."""
    parents = prepare.check(base, paths)
    pin = sealed_read(root / "plan.json")
    roster = sealed_read(root / "decisions.json")
    if (
        pin["config"] != {"source": parents["artifact_sha256"]}
        or pin["code"] != identity()
        or roster["records"].keys() != parents["records"].keys()
        or roster["plan"] != pin["artifact_sha256"]
    ):
        raise ValueError("Unverified numerical roster")
    return roster


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("public", type=Path, nargs="+")
    args = parser.parse_args()
    print(panel(args.root, args.base, args.public, args.workers)["artifact_sha256"])
