"""Fit, audit, and replay the frozen graph pipeline from public data only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_training

from . import causal_assess, flow, language, locks, release

VERSION = "graph-release-2"


def implementation():
    """No identifier, packet-specific threshold or supplied graph enters dispatch."""
    return {
        "pipeline": VERSION,
        "entry": locks.revision("pipeline"),
        "baseline": release.implementation(),
        "revision": flow.implementation(),
        "inference": causal_assess.implementation(),
    }


def _widen(baseline: dict) -> bool:
    """Do not widen past a refusal caused by an unsupported or disputed claim."""
    choice = baseline["choice"]
    return (
        baseline["engine"] == "portable"
        and baseline["route"] == "abstain"
        and choice["stage"] == "graph_and_replay"
        and {"excluded", "impossible"}.isdisjoint(choice["evidence"])
    )


def _diagnose(root: Path, baseline: dict, text: str, train: list) -> dict:
    if (
        baseline["engine"] != "portable"
        or baseline["choice"]["stage"] == "interpretation"
    ):
        return {"status": "no_declared_noise_law"}
    contract = language.interpret(text, train)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return causal_assess.audit(root, contract, train)
    except (ArithmeticError, np.linalg.LinAlgError) as err:
        return {
            "status": "unresolved_numerical_assessment",
            "reason": type(err).__name__,
        }


def action(chosen: dict, audit: dict) -> dict:
    """A hypothesis challenge may withhold an export. Never impose a new obligation."""
    evidence = chosen.get("evidence", {})
    challenged = any(
        q["scientific_disposition"] == "prohibition_contradicted"
        for q in audit.get("statements", {}).values()
    )
    if "impossible" in evidence:
        verdict = "clarify_specification_or_error_bound"
    elif "excluded" in evidence or challenged:
        verdict = "review_specification_or_noise_assumptions"
    elif chosen["route"] == "abstain":
        if chosen["reason"] == "unsupported_interpretation" or (
            chosen.get("stage") == "interpretation"
        ):
            verdict = "clarify_unread_instruction"
        elif chosen["work"].get("incomplete"):
            verdict = "expand_search_budget"
        else:
            verdict = "withhold_forecast_and_inspect_receipt"
    elif chosen["route"] == "warning":
        verdict = "retain_warning_and_competing_hypotheses"
    else:
        verdict = "issue_with_declared_scope"
    if challenged and chosen["route"] != "abstain":
        return {
            "route": "abstain",
            "reason": "open-family evidence challenges a ban",
            "action": verdict,
        }
    return {"route": chosen["route"], "reason": chosen["reason"], "action": verdict}


def fit(root: Path, prompt: str, rows: list[dict]) -> dict:
    """Fit from public inputs. The audit uses a fresh A-only roster internally."""
    train = orion_training.public_rows(prompt, rows)
    source = content_hash([prompt, train])
    code = implementation()
    with _lock(root):
        pin = locks.pin(root, {"public": source}, code)
        original = release.fit(root / "first", prompt, train)
        assessed = _diagnose(root / "assessment", original, prompt, train)
        revised = _widen(original)
        choice = (
            flow.fit(root / "revision", prompt, train)
            if revised
            else original["choice"]
        )
        if (
            implementation() != code
            or content_hash([prompt, train]) != source
            or original["public"] != source
            or choice["public"] != source
        ):
            raise ValueError("Pipeline changed during fit")
        item = action(choice, assessed)
        if item["route"] == "abstain" and choice["model"] is not None:
            # Do not pass a disputed fit to the prediction entry point.
            choice = sealed_write(
                root / "withheld.json",
                {
                    "engine": choice["engine"],
                    "public": source,
                    "model": None,
                    "route": "abstain",
                    "reason": item["reason"],
                    "receipt": choice["artifact_sha256"],
                },
            )
        return sealed_write(
            root / "export.json",
            {
                "protocol": VERSION,
                "semantics": content_hash(code),
                "engine": choice["engine"],
                "plan": pin,
                "public": source,
                "choice": choice,
                "training_only": True,
                **item,
                "first": {
                    "engine": original["engine"],
                    "route": original["route"],
                    "reason": original["reason"],
                    "receipt": original["artifact_sha256"],
                },
                "expanded": revised,
                "inference": assessed,
                "scope": "Only inference is confirmatory. Earlier fits exploratory.",
            },
        )


def fit_packet(root: Path, folder: Path) -> dict:
    return fit(root, *release.packet(folder))


def predict(export: dict, events: list[dict], *, alternative: int = 0) -> list[dict]:
    if (
        not release._verified(export)
        or export.get("protocol") != VERSION
        or export["semantics"] != content_hash(implementation())
        or export["route"] not in ("original", "warning")
        or any(export[k] != export["choice"][k] for k in ("engine", "route", "public"))
    ):
        raise ValueError("Require issued pipeline export")
    if export["engine"] == "continuous":
        return flow.predict(export["choice"], events, alternative=alternative)
    return release.forecast(export["choice"], events, alternative=alternative)


def summary(export: dict) -> dict:
    item = release.summary(export)
    item["action"] = export["action"]
    item["assessment"] = export["inference"]["status"]
    item["first"] = export["first"]
    if export["engine"] == "continuous" and export["choice"]["model"]:
        item["normalization"] = export["choice"]["model"]["settings"]
    return item


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(required=True, dest="action")
    run = cmds.add_parser("fit")
    run.add_argument("--public", type=Path, required=True)
    run.add_argument("--root", type=Path, required=True)
    forecast = cmds.add_parser("predict")
    forecast.add_argument("--export", type=Path, required=True)
    forecast.add_argument("--events", type=Path, required=True)
    forecast.add_argument("--out", type=Path)
    forecast.add_argument("--alternative", type=int, default=0)
    args = cli.parse_args(args)
    if args.action == "fit":
        output = summary(fit_packet(args.root, args.public))
    else:
        item = sealed_read(args.export)
        values = release.read_json(args.events)
        predictions = predict(item, values, alternative=args.alternative)
        output = {
            "export": item["artifact_sha256"],
            "events": content_hash(values),
            "alternative": args.alternative,
            "predictions": predictions,
        }
        if args.out:
            record = sealed_write(args.out, output)
            output = {
                "artifact_sha256": record["artifact_sha256"],
                "events": len(predictions),
            }
    print(json.dumps(output, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
