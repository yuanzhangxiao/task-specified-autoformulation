"""Connect the optional rate search to a fixed, verified discovery result."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.discovery_llm import protocol as p
from scripts.discovery_llm import runner as hosted
from scripts.discovery_llm.dialogue import Dialogue, Waiting
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.model_discovery import describe, fit, forecast, inputs, pipeline
from scripts.verification_feedback import revise

from . import field, policy, trials

KIND = "functional-revision-v1"
MODES = ("auto", "library")


def sources() -> dict:
    """Pin the parent engine, worker and additional numerical/grammar dependencies."""
    root = Path(__file__).resolve().parents[1]
    modules = (
        "function_revision",
        "function_arguments",
        "shape_arguments",
        "open_expansion",
        "shape_screen",
        "coupled_revision",
        "curve_families",
    )
    paths = [f for m in modules for f in (root / m).glob("*.py")]
    paths.extend(
        [
            Path(describe.__file__),
            Path(forecast.__file__),
            root / "efficient_assessment" / "pilot_check.py",
        ]
    )
    return {
        "base": pipeline.sources(),
        "hosted": hosted.sources(),
        "extension": {str(f.relative_to(root)): ids.sha(f) for f in sorted(paths)},
    }


def _profile(original: dict, mode: str, model: str | None, repetition: int | None):
    if mode not in MODES:
        raise ValueError("Unknown expansion policy")
    if mode == "library":
        if model or repetition is not None:
            raise ValueError("No new model for a library-only continuation")
        return None
    prev = original.get("language", {}).get("profile", {})
    name = model or prev.get("model")
    if not name:
        raise ValueError("Select a model for automatic family requests")
    index = prev.get("repetition", 0) if repetition is None else repetition
    profile = p.profile(name, index)
    if prev and profile != prev:
        raise ValueError("Use the same language model and repetition across stages")
    return profile


def _dialogue(dest, profile, base, verify, live, reply):
    if (
        (verify and (live or reply))
        or (live and reply)
        or (not profile and (reply or live))
    ):
        raise ValueError("Incompatible collection modes")
    if profile is None:
        return None
    prior = {
        d["response_id"]
        for r in base.get("language", {}).get("turns", [])
        for d in r["draws"]
        if d["response_id"]
    }
    d = Dialogue(dest / "language", profile, verify, live, ids=prior)
    if reply:
        d.receive(*reply)
    return d


def _ordinary(base: dict):
    if base["primary"] is None:
        return None
    main = base["strategies"][base["primary"]]
    return main["selected"][main["forecast"]]


def _unsupported(row: dict | None, dialog: Dialogue | None):
    if dialog and (dialog.folder.exists() or dialog.received):
        raise ValueError("No language turn on this model type")
    selected = None
    if row:
        selected = {
            "slot": "original",
            "source": "original",
            "readout": row["fit"]["option"]["readout"],
            "result": row["fit"]["result"],
            "review": row["assessment"],
        }
    return {
        "gate": {
            "ask": False,
            "reason": "algebraic_readout" if row else "no_primary_fit",
        },
        "selected": selected,
        "incumbent": "original" if row else None,
        "slots": [],
        "screen": None,
        "language": None,
        "extra_directions": None,
        "effort": {
            "starts": 0,
            "calls": 0,
            "audits": 0,
            "logical_calls": 0,
            "proposed_starts": 0,
            "http_attempts": 0,
        },
    }


def _costs(base: dict):
    arm = base["strategies"].get(base["primary"], {})
    return {
        "initial_starts": base["charged"],
        "initial_calls": base["numerical_calls"],
        "revision_starts": arm.get("charged", 0),
        "revision_calls": arm.get("numerical_calls", 0),
        "sketch_requests": base["sketch_requests"],
        "http_attempts": base.get("language", {}).get("attempts", 0),
    }


def explain(brief, r: dict) -> dict:
    """Describe the fitted mathematical model. Physical attribution stays open."""
    winner = r["selected"]
    info = {
        "model": r[ids.DIGEST],
        "parent": r["parent"],
        "keys": r["keys"],
        "settings": r["settings"],
        "covered": r["covered"],
        "unencoded": r["residuals"],
        "decision": r["gate"],
        "formally_supported": r["supported"],
        "physical_identity": "unestablished",
        "source": winner["source"] if winner else None,
    }
    if not winner:
        return info | {"equations": []}
    if "readout" in winner:
        equations = describe.integral(
            brief, winner["readout"], winner["result"]["theta"]
        )
    else:
        equations = field.equations(
            brief, winner["model"], winner["addition"], winner["result"]["theta"]
        )
    return info | {
        "equations": equations,
        "mathematical_review": winner["review"],
        "training_nmse": winner["result"]["loss"],
        "open_loop_only": True,
        "displacement_test": winner.get("deletion"),
    }


def summary(value: dict, interpretation: str) -> dict:
    best = value["selected"]
    return {
        ids.DIGEST: value[ids.DIGEST],
        "interpretation": interpretation,
        "status": "selected" if best else "no_eligible_fit",
        "mode": value["mode"],
        "model": value["profile"]["model"] if value["profile"] else None,
        "base": value["parent"],
        "base_effort": value["base_effort"],
        "before_nmse": value["before_nmse"],
        "training_nmse": best["result"]["loss"] if best else None,
        "forecast": best["slot"] if best else None,
        "source": best["source"] if best else None,
        "would_ask": value["gate"]["ask"],
        "launch_reason": value["gate"]["reason"],
        "recheck": value.get("recheck"),
        "effort": value["effort"],
        "full_formal_support": value["supported"],
        "physical_identity": "unestablished",
    }


def expand(
    packet: Path,
    request: Path,
    base_dir: Path,
    pin: str,
    dest: Path,
    *,
    mode: str = "auto",
    model: str | None = None,
    repetition: int | None = None,
    reply: tuple[Path, str] | None = None,
    live: bool = False,
    verify: bool = False,
) -> dict:
    """Continue the same fitting set. No future requests or scores enter this API."""
    if dest.resolve().is_relative_to(base_dir.resolve()):
        raise ValueError("Use separate expansion and base directories")
    fit.workspace(packet, dest, verify, "result.json")
    problem = inputs.load(packet, request)
    _, base = forecast.model(packet, base_dir, pin)
    if (
        base["inputs"] != problem.identity
        or base["covered"] != problem.context.program.covered
        or base["primary"] not in {pipeline.MAIN, None}
    ):
        raise ValueError("Use the same public training contract and original policy")
    profile = _profile(base, mode, model, repetition)
    code = sources()
    config = {
        "kind": KIND,
        "mode": mode,
        "profile": profile,
        "original": pin,
        "identity": problem.identity,
    }
    with _lock(dest):
        complete = (dest / "result.json").exists()
        locked = verify or complete
        if locked and not (dest / "plan.json").is_file():
            raise ValueError("Missing expansion plan")
        plan = locks.pin(dest, config, code)
        dialog = _dialogue(dest, profile, base, verify, live, reply)
        ledger = trials.Ledger(problem, dest, plan, locked)
        row = _ordinary(base)
        try:
            if row is None or "readout" in row["fit"]["option"]:
                extra = _unsupported(row, dialog)
            else:
                extra = policy.revise_rate(ledger, trials.parent(problem, row), dialog)
        except Waiting as wait:
            return {
                "status": "awaiting_responses",
                "stage": "function",
                "base": pin,
                "model": profile["model"],
                "repetition": profile["repetition"],
                "plan": str(wait.path),
                "plan_sha256": wait.pin,
            }
        if sources() != code or inputs.fingerprint(packet, request) != problem.identity:
            raise ValueError("Changed method or inputs during the search")
        ids.read(base_dir / "result.json", pin)
        if dialog and dialog.log:
            dialog.check()
        winner = extra["selected"]
        supported = bool(
            base["covered"] and winner and winner["review"]["grade"] == "supported"
        )
        common = {
            k: base[k]
            for k in ("inputs", "settings", "packet", "keys", "covered", "residuals")
        }
        output = (
            common
            | extra
            | {
                "plan": plan,
                "kind": KIND,
                "parent": pin,
                "base_effort": _costs(base),
                "profile": profile,
                "mode": mode,
                "supported": supported,
                "physical_identity": "unestablished",
                "before_nmse": row["fit"]["result"]["loss"] if row else None,
            }
        )
        tag = revise.record(dest, "result", output, locked)
        value = ids.read(dest / "result.json", tag)
        interpretation = revise.record(
            dest, "interpretation", explain(problem.data.brief, value), verify
        )
        return summary(value, interpretation)
