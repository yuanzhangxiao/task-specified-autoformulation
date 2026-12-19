"""Experimental simultaneous-response add-on. A prediction uses only declared inputs.

Retain the original scientific disclosure and decision, independently of whether
the intervention check finds a repair. No statistical claim is transferred from
the frozen forecast to an experimental challenger.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import integrated_forecast
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release, research

from . import audit, isolation, policy, strict, structure

VERSION = "experimental-response-1"


def identity():
    return {
        "protocol": VERSION,
        "research": research.identity(),
        "repair": strict.implementation(),
        "entry": content_hash(Path(__file__).read_text()),
    }


def _recommend(parent, trial, extra, mode):
    if mode not in ("metrics", "exact"):
        raise ValueError("Expected metrics or exact")
    if parent["route"] == "abstain":
        return None
    if mode == "metrics":
        return policy.candidate(trial["experiment"])
    if extra is None:
        raise ValueError("Expected preservation control")
    m = None
    if extra["primary"]:
        m = parent["payload"]["choice"]["model"]
    return strict.compare(m, trial, extra)["strict"]


def fit(root: Path, public: Path, *, mode: str = "exact") -> dict:
    """From one public task and train packet to a bound experimental recommendation."""
    if mode not in ("metrics", "exact"):
        raise ValueError("Unknown protection method")
    public = public.resolve(strict=True)
    if not public.name:
        raise ValueError("Expected a named packet directory")
    with _lock(root):
        prompt, rows = release.packet(public)
        method = identity()
        name = public.name
        config = {"public": content_hash([prompt, rows]), "mode": mode, "packet": name}
        plan = locks.pin(root, config, method)
        base = root / "basis" / name
        disclosure = research.fit(base, public)
        parent = sealed_read(base / "fit/export.json")
        if disclosure["export"] != parent["artifact_sha256"]:
            raise ValueError("Stale disclosure")
        trial = policy.fit(root / "revision", prompt, rows, export=parent)
        extra = None
        if mode == "exact":
            strict._job(
                (
                    root / "exact",
                    public,
                    "fit",
                    {"public": config["public"], "omit": []},
                    base.parent,
                    method["repair"],
                )
            )
            extra = sealed_read(root / "exact" / "isolated.json")
        recommendation = _recommend(parent, trial, extra, mode)
        finding = trial["experiment"].get("diagnostic", {})
        witness = finding.get("primary")
        if parent["route"] == "abstain":
            state = "abstained"
        elif recommendation:
            state = "experimental_repair"
        elif witness:
            state = "unresolved_response"
        else:
            state = trial["experiment"]["decision"]
        if identity() != method:
            raise ValueError("Source changed while fitting")
        return sealed_write(
            root / "result.json",
            locks.plain(
                {
                    "protocol": VERSION,
                    "plan": plan,
                    "method": content_hash(method),
                    "config": config,
                    "disclosure": disclosure["artifact_sha256"],
                    "parent": parent["artifact_sha256"],
                    "revision": trial["artifact_sha256"],
                    "strict": extra["artifact_sha256"] if extra else None,
                    "registered_route": parent["route"],
                    "registered_reason": parent["reason"],
                    "action": state,
                    "witness": witness,
                    "choice": recommendation["id"] if recommendation else None,
                    "chosen_model": recommendation["model"] if recommendation else None,
                    "repair_statistics": recommendation["audit"]
                    if recommendation
                    else None,
                    "training_only": True,
                    "scope": (
                        "Exploratory response revision. Registered forecast and "
                        "scientific statements remain separate."
                    ),
                }
            ),
        )


def predict(root: Path, events: list[dict]) -> dict:
    result = sealed_read(root / "result.json")
    plan = sealed_read(root / "plan.json")
    config = plan["config"]
    name = config["packet"]
    if (
        result["protocol"] != VERSION
        or name != Path(name).name
        or name in {"", ".", ".."}
        or result["config"] != config
        or plan["artifact_sha256"] != result["plan"]
        or plan["code"] != identity()
        or result["method"] != content_hash(plan["code"])
        or result["training_only"] is not True
    ):
        raise ValueError("Unverified recommendation")
    base = root / "basis" / name
    parent = sealed_read(base / "fit" / "export.json")
    trial = sealed_read(root / "revision" / "decision.json")
    extra = (
        sealed_read(root / "exact" / "isolated.json")
        if config["mode"] == "exact"
        else None
    )
    if (
        parent["route"] == "abstain"
        or result["parent"] != parent["artifact_sha256"]
        or result["registered_route"] != parent["route"]
        or trial["parent"] != result["parent"]
        or trial["public"] != config["public"]
        or result["revision"] != trial["artifact_sha256"]
        or (extra["artifact_sha256"] if extra else None) != result["strict"]
    ):
        raise ValueError("No bound and eligible parent for this repair")
    item = _recommend(parent, trial, extra, config["mode"])
    if (item["id"] if item else None) != result["choice"] or (
        item["model"] if item else None
    ) != result["chosen_model"]:
        raise ValueError("Changed recommendation")
    registered = research.predict(base, events)
    if registered["report"] != result["disclosure"]:
        raise ValueError("Mismatched scientific report")
    challenger = None
    if item:
        model = item["model"]
        structure.verify(model)
        challenger = integrated_forecast.predict(model, events)
        audit._reported_domain(model, challenger)
        if config["mode"] == "exact":
            m = parent["payload"]["choice"]["model"]
            y = result["witness"]["target"]
            if not isolation.verify(m, model, item["audit"], y)["passed"] or any(
                p[q] != s[q]
                for p, s in zip(challenger, registered["predictions"], strict=True)
                for q in p
                if q != y
            ):
                raise ValueError("Unchanged output differed at prediction")
    return {
        "result": result["artifact_sha256"],
        "action": result["action"],
        "registered": registered,
        "experimental": challenger,
        "scope": result["scope"],
    }


def main(args=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("--root", required=True, type=Path)
    train.add_argument("--public", required=True, type=Path)
    train.add_argument("--mode", choices=["metrics", "exact"], default="exact")
    issue = sub.add_parser("predict")
    for option in ("root", "events", "out"):
        issue.add_argument("--" + option, required=True, type=Path)
    opts = cli.parse_args(args)
    if opts.command == "fit":
        item = fit(opts.root, opts.public, mode=opts.mode)
        brief = {
            k: item[k]
            for k in (
                "artifact_sha256",
                "choice",
                "action",
                "registered_route",
                "registered_reason",
                "scope",
            )
        }
    else:
        item = sealed_write(
            opts.out, predict(opts.root, release.read_json(opts.events))
        )
        brief = {
            "artifact_sha256": item["artifact_sha256"],
            "action": item["action"],
            "file": str(opts.out),
        }
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
