"""One public fit and forecasting boundary. Select by contract before scoring."""

from __future__ import annotations

import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_complements, orion_signed, orion_training

from . import language, locks, panel, pool, portable, protected

VERSION = "graph-release-1"


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Duplicate JSON field")
        out[key] = value
    return out


def read_json(path: Path):
    """Refuse ambiguous keys and nonstandard nonfinite JSON constants."""

    def reject(_):
        raise ValueError("Nonfinite number")

    return json.loads(
        path.read_text(), object_pairs_hook=_unique, parse_constant=reject
    )


def packet(path: Path) -> tuple[str, list[dict]]:
    """The only files consulted are a prompt and a training split."""
    prompt, source = orion_complements.files(path)
    text = prompt.read_text()
    data = read_json(source)
    if not isinstance(data, dict):
        raise ValueError("Expected a training object")
    if set(data) == {"sha256", "value"}:
        return panel.data(path)
    if set(data) != {"name", "rows"} or data["name"] != "train":
        raise ValueError("Expected the train packet with exactly name and rows")
    return text, orion_training.public_rows(text, data["rows"])


def route(prompt: str, rows: list[dict]) -> str:
    """Never reroute a scientific failure to a more permissive alternative."""
    if language.portable(prompt):
        return "portable"
    engine = orion_signed.joint
    read = engine.prose_reader.incumbent(prompt, rows)
    if read and orion_signed.engine.FREE in read[1]["target_domains"].values():
        orion_signed.engine.domains(read[1])
        if (
            engine.integrated_specification.assess(read[1], rows)["status"]
            != "conflict"
        ):
            return "signed"
    return "protected"


def implementation() -> dict:
    return {
        "version": VERSION,
        "code": locks.revision("release", "panel", "__main__"),
        "portable": portable.implementation(),
        "protected": protected.implementation(),
        "signed": orion_signed.implementation(),
        "reader": content_hash(Path(panel.public.__file__).read_text()),
        "files": content_hash(Path(orion_complements.__file__).read_text()),
    }


def _signed(root: Path, text: str, train: list[dict]) -> dict:
    chosen = orion_signed.fit_public(
        root / "fit",
        text,
        train,
        parents=protected.POLICY["parents"],
        calls=protected.POLICY["calls"],
        recovery=protected.POLICY["recovery"],
        constructor=pool.generate,
        constructor_id=pool.constructor_id(),
    )
    fields = {
        n: chosen[n]
        for n in ("route", "reason", "stage", "work", "model", "joint_disposition")
    }
    audit = None
    if chosen["model"]:
        audit = protected.review(chosen["model"], train)
        if not audit["admissible"]:
            fields.update(
                route="abstain",
                model=None,
                reason="effective graph fails public or conditional cuts",
            )
    return sealed_write(
        root / "export.json",
        locks.plain(
            fields
            | {
                "engine": "signed",
                "public": content_hash([text, train]),
                "fit_receipt": chosen["artifact_sha256"],
                "graph_review": audit,
                "observation_scope": "training only",
            }
        ),
    )


def fit(root: Path, prompt: str, rows: list[dict]) -> dict:
    """Freeze the engine and its inputs as well as the actual model decision."""
    train = orion_training.public_rows(prompt, rows)
    code = implementation()
    engine = route(prompt, train)
    source = content_hash([prompt, train])
    with _lock(root):
        plan = locks.pin(root, {"public": source, "engine": engine}, code)
        train_one = {
            "portable": portable.fit,
            "protected": protected.fit,
            "signed": _signed,
        }
        result = train_one[engine](root / engine, prompt, train)
        if (
            result["engine"] != engine
            or result["public"] != source
            or code != implementation()
            or ((result["model"] is None) != (result["route"] == "abstain"))
        ):
            raise ValueError("Training or deployment receipt differs")
        return sealed_write(
            root / "export.json",
            {
                "protocol": VERSION,
                "plan": plan,
                "engine": engine,
                "public": source,
                "semantics": content_hash(code),
                "route": result["route"],
                "reason": result["reason"],
                "choice": result,
            },
        )


def fit_packet(root: Path, folder: Path) -> dict:
    return fit(root, *packet(folder))


def _verified(record: dict) -> bool:
    return record.get("artifact_sha256") == content_hash(
        {k: v for k, v in record.items() if k != "artifact_sha256"}
    )


def forecast(choice: dict, events: list[dict], *, alternative: int = 0) -> list[dict]:
    """A sealed engine choice never sees post-start target measurements."""
    if (
        not isinstance(events, list)
        or not events
        or not _verified(choice)
        or choice.get("route") not in ("warning", "original")
    ):
        raise ValueError("Require verified forecast and nonempty events")
    if choice["engine"] == "portable":
        return portable.predict(choice, events, alternative=alternative)
    if alternative != 0:
        raise ValueError("Only one equation set available")
    if choice["engine"] == "signed" and choice["graph_review"]["admissible"]:
        return orion_signed.predict(choice["model"], events)
    return protected.predict(choice, events)


def predict(export: dict, events: list[dict], *, alternative: int = 0) -> list[dict]:
    if (
        not _verified(export)
        or export.get("protocol") != VERSION
        or export["semantics"] != content_hash(implementation())
        or any(export[k] != export["choice"][k] for k in ("engine", "route", "public"))
    ):
        raise ValueError("Expected unmodified release and export")
    return forecast(export["choice"], events, alternative=alternative)


def summary(export: dict) -> dict:
    r = export["choice"]
    return {k: export[k] for k in ("artifact_sha256", "engine", "route", "reason")} | {
        "alternatives": len(r.get("alternatives", [])),
        "assessment": r.get("assessment", {}).get("status", "no_declared_noise_law"),
        "equations": (r["model"] or {}).get("display", []),
    }
