"""Fit a single paired training job and authenticate its common numerical prefix."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.discovery_llm import protocol as p
from scripts.discovery_llm import runner as hosted
from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import batch
from scripts.function_revision import runner
from scripts.model_discovery import explain, inputs, pipeline

from . import registry


def arm_names(rep: int | None) -> tuple[str, ...]:
    if rep is None:
        return "algorithm", "algorithm_library"
    if type(rep) is not int or rep not in registry.REPS:
        raise ValueError("Unregistered repetition")
    return tuple(f"{k}.s{rep}" for k in ("frozen", "library", "successor"))


def transfer(root: Path, stage: str, tag: str) -> tuple[Path, str]:
    """Validate the complete attempt journal, including refusals, offline."""
    if not registry.HEX.fullmatch(tag) or stage not in ("initial", "function"):
        raise ValueError("Malformed request binding")
    source = root / "transfers" / stage
    filepath = source / "jobs" / f"{tag}.json"
    plan = p.load(filepath, tag)
    p.validate(plan)
    if plan["turn"] != int(stage == "function"):
        raise ValueError("Unexpected graph feedback")
    row = batch.receive(filepath, tag)
    return source / "cache" / tag / "responses.json", row[p.SEAL]


def timed(
    dest: Path, label: str, expected: dict, fit: Callable[[bool], dict], verify: bool
) -> dict:
    """Bind incremental CPU effort and preserve interrupted attempts explicitly."""
    folder = dest / "work" / label
    reservation = folder / "start.json"
    done = folder / "complete.json"
    with _lock(folder):
        cached = done.is_file()
        resumed = reservation.is_file()
        if verify and not cached:
            raise ValueError("Missing completed receipt")
        tag = p.save(reservation, expected, verify=verify or cached)
        t, wall = time.process_time_ns(), time.monotonic_ns()
        summary = fit(cached)
        record = {"reservation": tag, "result": summary}
        if not cached:
            p.save(
                done,
                record
                | {
                    "cpu_ns": time.process_time_ns() - t,
                    "wall_ns": time.monotonic_ns() - wall,
                    "interrupted": resumed,
                },
            )
        saved = p.load(done)
        if {k: saved[k] for k in record} != record or min(
            saved["cpu_ns"], saved["wall_ns"]
        ) < 0:
            raise ValueError("Different deterministic training replay")
        return saved | {"receipt": p.digest(saved)}


def base_fit(
    packet: Path,
    request: Path,
    dest: Path,
    rep: int | None,
    reply: tuple[Path, str] | None,
    verify: bool,
) -> dict:
    """Both initialization modes use the registered fixed-order decision code."""
    if rep is None:
        if reply is not None:
            raise ValueError("No sketch for algorithm-only")
        result = pipeline.run(packet, request, dest, order="static", verify=verify)
        interpretation = explain.run(
            packet, request, dest, result[p.SEAL], verify=verify
        )
        summary = pipeline.summary(result) | {"interpretation": interpretation}
        if result["sketch_requests"] or "language" in result:
            raise ValueError("Unexpected model activity")
    else:
        if not reply:
            raise ValueError("Missing authenticated initial reply")
        summary = hosted.run(
            packet,
            request,
            dest,
            model=registry.MODEL,
            repetition=rep,
            replies=() if verify else (reply,),
            iterative=False,
            verify=verify,
        )
        result = ids.read(dest / "result.json", summary[p.SEAL])
        language = result["language"]
        (turn,) = language["turns"]
        if (
            language["policy"] != "static"
            or language["profile"] != p.profile(registry.MODEL, rep)
            or turn["turn"] != 0
            or turn["replies"] != reply[1]
            or turn["plan"] != p.load(*reply)["plan"]
            or result["sketch_requests"] != 4
        ):
            raise ValueError("Changed graph dialogue or profile")
    if (
        result["inputs"] != inputs.fingerprint(packet, request)
        or not 0 <= result["charged"] <= 40
        or not 0 <= summary.get("extra_starts", 0) <= 20
        or result["numerical_calls"] > result["charged"] * 108
        or set(result["strategies"]) not in (set(), {"initial", "revision"})
    ):
        raise ValueError("Changed graph budget or contract")
    return summary


def continuation(
    packet: Path,
    request: Path,
    base: Path,
    graph_tag: str,
    dest: Path,
    mode: str,
    verify: bool,
    reply: tuple[Path, str] | None = None,
) -> dict:
    """Pause at the genuine function gate without substituting a default answer."""
    result = runner.expand(
        packet,
        request,
        base,
        graph_tag,
        dest,
        mode=mode,
        reply=None if verify else reply,
        verify=verify,
    )
    if result["status"] == "awaiting_responses":
        if mode != "auto" or verify or result["stage"] != "function" or reply:
            raise ValueError("Unexpected waiting stage")
        plan = p.load(Path(result["plan"]), result["plan_sha256"])
        return {"pending": result["plan_sha256"], "screen": plan["previous"]}
    record = ids.read(dest / "result.json", result[p.SEAL])
    if (
        record["parent"] != graph_tag
        or record["mode"] != mode
        or record["effort"]["starts"] > 7
        or record["effort"]["calls"] > 108 * record["effort"]["starts"]
        or record["effort"]["logical_calls"] != int(bool(reply))
        or (
            reply
            and (
                record["language"]["replies"] != reply[1]
                or record["language"]["plan"] != p.load(*reply)["plan"]
            )
        )
    ):
        raise ValueError("Unexpected function effort or parent")
    return result


def _plain(item):
    """Two actions are the same if only their checkpoint hashes differ."""
    if isinstance(item, dict):
        return {
            k: _plain(v)
            for k, v in item.items()
            if k not in {"plan", "receipt", p.SEAL}
        }
    if isinstance(item, list):
        return [_plain(v) for v in item]
    return item


def screen_at(folder: Path, result: dict):
    if result["screen"] is None:
        return None
    return ids.read(folder / "screen.json", result["screen"])


def check_pair(left: Path, right: Path, lib: dict, alternate: dict, base: str) -> str:
    """Exact comparison of the ODE, vectors, diagnostics and pre-invitation trials."""
    control = ids.read(left / "result.json", lib[p.SEAL])
    first = screen_at(left, control)
    if control["mode"] != "library" or control["parent"] != base or control["language"]:
        raise ValueError("Wrong matched control")
    if "pending" in alternate:
        other = ids.read(right / "screen.json", alternate["screen"])
        if not control["gate"]["ask"] or alternate["pending"] != p.digest(
            p.load(right / "language/1/plan.json", alternate["pending"])
        ):
            raise ValueError("Unjustified invitation")
    else:
        trial = ids.read(right / "result.json", alternate[p.SEAL])
        other = screen_at(right, trial)
        if (
            trial["parent"] != base
            or trial["mode"] != "auto"
            or trial["gate"] != control["gate"]
            or bool(trial["language"]) != trial["gate"]["ask"]
        ):
            raise ValueError("Mismatched function opportunity")
        if not trial["gate"]["ask"] and (
            _plain(trial["selected"]) != _plain(control["selected"])
            or trial["effort"] != control["effort"]
            or _plain(trial["slots"]) != _plain(control["slots"])
        ):
            raise ValueError("Policies differ without an invitation")
    if _plain(first) != _plain(other):
        raise ValueError("Different prefix between library and language")
    return ids.content_hash(_plain(first))
