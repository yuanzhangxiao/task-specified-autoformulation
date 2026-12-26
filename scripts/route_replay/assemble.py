"""Ordered parent assembly for a fresh numbered public construction, before revision."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.formal_task import Task, decode
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all.score import _scales
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import neutral, positions
from scripts.graph_release import locks, release
from scripts.phase_c_run import decision, evidence
from scripts.protected_rehearsal import predict

from . import api, archive, parents, routes


def export(
    construction: Path, expected: str, packet: Path, formal: Task, out: Path
) -> dict:
    """Replace a first-model-only snapshot using bound training receipts.

    construction is the directory with delivery/ and portable/ written by the
    original constructor. expected pins portable/manifest.json. packet is a
    numbered training directory. formal restores the public spellings.
    """
    for path in (construction, packet):
        if out.resolve().is_relative_to(
            path.resolve()
        ) or path.resolve().is_relative_to(out.resolve()):
            raise ValueError("Keep the source snapshot separate")
    manifest = ids.read(construction / "portable/manifest.json", expected)
    text, rows = release.packet(packet)
    tag = content_hash([text, rows])
    if manifest["training_only"] is not True:
        raise ValueError("Only training construction is supported")
    candidates = [item for item in manifest["tasks"].values() if item["public"] == tag]
    if not candidates or any(x != candidates[0] for x in candidates):
        raise ValueError("Training packet absent or ambiguous")
    spec = candidates[0]
    numbered, _, names = positions.number(formal, [])
    if numbered != decode(text, rows) or len(rows) != spec["forecasts"]:
        raise ValueError("Inconsistent formal declaration or population")
    _, raw = neutral.substitute(numbered, rows, names)
    delivery = construction / "delivery"
    report = ids.read(delivery / "results.json", manifest["results"])
    ledger = ids.read(delivery / "issued.json", report["issued"])
    selected = ids.read(delivery / "selected.json", ledger["selected"])
    if not report["training_only"] or selected["models"][tag] != spec["decision"]:
        raise ValueError("Unverified original choice")
    prior = ids.read(delivery / tag / "replay/issued.json", ledger["forecasts"][tag])
    with _lock(out):
        code = parents.identity() | {"assemble.py": ids.sha(Path(__file__))}
        pin = locks.pin(out, {"archive": expected, "packet": tag, "names": names}, code)
        archive.copy_models(construction / "portable" / tag, out / "base", spec)
        item, models = decision.load(out / "base", spec["decision"])
        proof = sealed_read(out / "base/constraints.json")["value"]
        if (
            item["public"] != tag
            or item["order"] != spec["order"]
            or item["events"] != [q["trajectory_id"] for q in rows]
            or len(set(item["events"])) != len(rows)
            or proof != locks.plain(evidence.constraints(text, rows))
        ):
            raise ValueError("Wrong event order or declaration")
        kind, results = routes.fitting(
            item, models, list(map(inputs, rows)), prior, spec["predicted"]
        )
        name = item["order"][0]
        rule = {
            "format": predict.FORMAT,
            "implementation": predict.implementation(),
            "revision": item[ids.DIGEST],
            "base": item[ids.DIGEST],
            "primary": None,
            "graph": item["reviews"][name],
            "scales": _scales(rows),
        }
        data = parents.envelope(out, item, rows, results, rule, formal.model_dump())
        snapshot = ids.write(
            out / "parent.json",
            data
            | {
                "plan": pin,
                "stage": "parent",
                "kind": kind,
                "proof": proof,
                "record": models[name],
                "history": prior[ids.DIGEST],
                "portable": expected,
                "training": content_hash(raw),
                "budget": archive.costs([]),
            },
        )
        return api.load_parent(out, snapshot[ids.DIGEST])
