"""Full training fits, sealed recommendations and outcome-free replay in that order."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import cohort, decision, metrics, rollout


def identity() -> dict:
    return {
        "version": "full-training-suite-1",
        "driver": content_hash(Path(__file__).read_text()),
        "rollout": content_hash(rollout.identity()),
        "metrics": metrics.identity(),
    }


def _fit(dest: Path, source: Path, receipt: dict) -> str:
    if (dest / "recommendation.json").is_file():
        result, _ = decision.load(dest)
        if sealed_read(dest / "plan.json")["config"]["parent"] != receipt:
            raise ValueError("Different original training pool")
    else:
        result = decision.finalize(dest, source, receipt)
    print("recommend", dest.name[:12], result["order"][0], flush=True)
    return result["artifact_sha256"]


def _issue(dest: Path, folder: Path, stamp: str, requests: list[dict]) -> str:
    saved = rollout.batch(dest, folder, stamp, requests)
    print("replay", folder.name[:12], len(requests), flush=True)
    return saved["artifact_sha256"]


def _rows(packet: Path, digest: str) -> list[dict]:
    text, rows = release.packet(packet)
    if digest != content_hash([text, rows]):
        raise ValueError("Changed public fitting data")
    return rows


def _bind(directory: Path, choice: str, issue: str) -> tuple[dict, dict, dict]:
    packet, _ = decision.load(directory, expected=choice)
    logic = sealed_read(directory / "constraints.json")
    replay = sealed_read(directory / "replay/issued.json")
    if (
        packet["artifact_sha256"] != choice
        or replay["artifact_sha256"] != issue
        or logic["plan"] != packet["plan"]
        or packet["constraints"] != content_hash(logic["value"])
        or replay["decision"] != choice
    ):
        raise ValueError("Input design, equation choice or trajectory mismatch")
    return packet, logic["value"], replay


def _score(folder: Path, packet: Path, tag: str, choice: str, issue: str) -> dict:
    saved, logic, replay = _bind(folder, choice, issue)
    rows = _rows(packet, tag)
    if saved["public"] != tag:
        raise ValueError("Changed recommendation")
    result = metrics.compare(rows, replay, saved, logic)
    print("score", tag[:12], result["selected"], result["reported"]["mean"], flush=True)
    return result


def _plan(root: Path, paths: list[Path]) -> tuple[dict, dict, dict, dict]:
    roster, config = cohort.verify(root / "cohort", paths)
    packets = {config[p.name]["public"]: p for p in sorted(paths)}
    descriptors = {d["public"]: d for d in config.values()}
    plan = {"cohort": roster["artifact_sha256"], "public": config}
    return plan, descriptors, roster["fits"], packets


def run(root: Path, paths: list[Path], workers: int = 1) -> dict:
    """Start from public packets. No import of earlier runs and no fold filtering."""
    if workers < 1:
        raise ValueError("Positive worker count required")
    cohort.panel.valid(root, paths)
    base = root / "cohort"
    if not (base / "roster.json").is_file():
        cohort.fit(base, paths, workers)
    plan, desc, pool, packets = _plan(root, paths)
    folder = root / "delivery"
    with _lock(folder):
        code = identity()
        pin = locks.pin(folder, plan, code)
        cases = {k: folder / k for k in sorted(pool)}
        selections = execute(
            _fit,
            {k: (d, cohort.fitting(base, desc[k]), pool[k]) for k, d in cases.items()},
            workers,
        )
        chosen = sealed_write(
            folder / "selected.json", {"plan": pin, "models": selections}
        )
        jobs = {
            k: (
                d / "replay",
                d,
                selections[k],
                [inputs(e) for e in _rows(packets[k], k)],
            )
            for k, d in cases.items()
        }
        issued = execute(_issue, jobs, workers)
        forecast = sealed_write(
            folder / "issued.json",
            {"selected": chosen["artifact_sha256"], "forecasts": issued},
        )
        scored = execute(
            _score,
            {k: (d, packets[k], k, selections[k], issued[k]) for k, d in cases.items()},
            workers,
        )
        results = {n: scored[row["public"]] for n, row in plan["public"].items()}
        if code != identity() or plan != _plan(root, paths)[0]:
            raise ValueError("Changed implementation or public data")
        return sealed_write(
            folder / "results.json",
            locks.plain(
                {
                    "plan": pin,
                    "training_only": True,
                    "issued": forecast["artifact_sha256"],
                    "summary": metrics.suite(results),
                    "tasks": results,
                }
            ),
        )


def check(root: Path, paths: list[Path]) -> tuple[dict, dict]:
    """Verify the exact recommendations, forecasts and scores used in reporting."""
    folder = root / "delivery"
    plan, _, _, packets = _plan(root, paths)
    key = cold.check_plan(folder, plan, identity())
    choice = sealed_read(folder / "selected.json")
    issued = sealed_read(folder / "issued.json")
    result = sealed_read(folder / "results.json")
    if (
        not choice["plan"] == key == result["plan"]
        or not result["training_only"]
        or issued["selected"] != choice["artifact_sha256"]
        or result["issued"] != issued["artifact_sha256"]
        or not set(packets) == set(choice["models"]) == set(issued["forecasts"])
        or result["tasks"].keys() != plan["public"].keys()
        or result["summary"] != metrics.suite(result["tasks"])
    ):
        raise ValueError("Export or roster changed")
    for name, spec in plan["public"].items():
        k = spec["public"]
        actual = _score(
            folder / k, packets[k], k, choice["models"][k], issued["forecasts"][k]
        )
        if locks.plain(actual) != result["tasks"][name]:
            raise ValueError("Inconsistent scoring record")
    return plan, result
