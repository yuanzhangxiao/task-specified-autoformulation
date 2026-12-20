"""Fit a single public packet and predict without labels, or explicitly decline."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_training
from scripts.forecast_all import issue
from scripts.graph_release import locks, release
from scripts.orion_feedback import model as feedback

from . import balance, contract

VERSION = "mathematical-roles-1"


def identity():
    return {
        "version": VERSION,
        "balance": balance.identity(),
        "feedback": feedback.implementation(),
        "reader": content_hash(Path(contract.__file__).read_text()),
        "training": content_hash(Path(orion_training.__file__).read_text()),
        "entry": content_hash(Path(__file__).read_text()),
        "verification": content_hash(Path(issue.__file__).read_text()),
        "public": content_hash(Path(release.__file__).read_text()),
    }


def _fit(root: Path, parse: dict, rows: list[dict]) -> dict:
    roles = parse["contract"]
    if not roles:
        return {"status": "unsupported", "reason": parse["reason"]}
    try:
        if roles["family"] == "balance":
            fitted = balance.train(root / "balance", roles, rows)
            selected = fitted["selected"]
            if selected is None:
                return {
                    "status": "unresolved",
                    "reason": "No stable active balance",
                    "search": fitted,
                }
            models = {
                k: v["chosen"]
                for k, v in fitted["comparisons"].items()
                if v["chosen"] is not None
            }
            model = fitted["roster"][selected]
            variants = {"selected": selected, **models}
        else:
            fitted = feedback.comparison(rows, checkpoint=root / "feedback")
            eligible = {k: k for k, m in fitted["models"].items() if "failure" not in m}
            variants = {"selected": fitted["chosen"], **eligible}
            model = fitted["models"][fitted["chosen"]]
    except (ValueError, ArithmeticError) as exc:
        # A rejected input or failed trial must never launder a changed checkpoint.
        if not isinstance(exc, ArithmeticError) and str(exc) not in {
            "No qualified feedback structure on this training subset",
            "Unexcited input or constant output",
            "Outside the current port assignment budget",
            "Constant target or unexcited external input",
            "Identical signals leave assignment unresolved",
        }:
            raise
        return {"status": "unresolved", "reason": str(exc)}
    return {
        "status": "graph",
        "models": variants,
        "search": fitted,
        "training_nmse": model["training_nmse"],
        "optimizer_converged": bool(model["converged"]),
    }


def fit(root: Path, text: str, rows: list[dict]) -> dict:
    """No packet name, held-out design or pre-existing equation enters fitting."""
    train = orion_training.public_rows(text, rows)
    parse = contract.screen(text, train)
    source = content_hash([text, train])
    method = identity()
    with _lock(root):
        pin = locks.pin(root, {"training": source}, method)
        answer = locks.stage(root, "estimation", pin, lambda: _fit(root, parse, train))
        if identity() != method or source != content_hash([text, train]):
            raise RuntimeError("Implementation or inputs changed")
        return sealed_write(
            root / "export.json",
            locks.plain(
                {
                    "plan": pin,
                    "training": source,
                    "method": content_hash(method),
                    "training_only": True,
                    "projection": parse,
                    "scientific_status": "unresolved",
                    **answer,
                }
            ),
        )


def check(export: dict):
    if (
        not release._verified(export)
        or export.get("method") != content_hash(identity())
        or not export.get("training_only")
        or export.get("scientific_status") != "unresolved"
    ):
        raise ValueError("Unverified automatic construction result")


def _one(export: dict, event: dict, arm: str):
    index = export["models"][arm]
    search = export["search"]
    if export["projection"]["contract"]["family"] == "balance":
        return balance.predict(search, event, trial=index)
    return feedback.predict(search["models"][index], event)


def predict(export: dict, events: list[dict], *, arm: str = "selected"):
    check(export)
    if not events or export.get("status") != "graph" or arm not in export["models"]:
        raise ValueError("No such executable graph or missing events")
    return [_one(export, e, arm) for e in events]


def issue_all(export: dict, requests: dict) -> dict:
    """Record every planned forecast and keep numerical failure visible."""
    check(export)
    if export["status"] != "graph":
        return {}
    c = export["projection"]["contract"]
    layout = {
        "inputs": c["drivers"],
        "auxiliaries": c["auxiliaries"],
        "initial": [c["target"]],
        "covariates": [],
    }
    arms = {}
    for arm in export["models"]:
        entries = {}
        for key, e in sorted(requests.items()):
            issue.validate(layout, e)

            def one(e=e, arm=arm):
                return _one(export, e, arm), {}

            entries[key] = issue._attempt(one, e, {})
        arms[arm] = entries
    return arms
