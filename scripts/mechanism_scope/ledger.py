"""Join two prospective prediction locks by equation and event, after scoring only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import decide, panel

from . import controls, deltas, paired, results, review

MODES = ("paired", "direct")


@dataclass(frozen=True)
class Study:
    folder: Path
    comparison: str
    pairs: str


@dataclass(frozen=True)
class Locked:
    src: Study
    decisions: dict
    scores: dict
    designs: dict
    pairs: dict

    def selection(self, k):
        return ids.read(
            self.src.folder / "selected" / k / "selection.json",
            self.decisions["tasks"][k],
        )


def load(entry: Study):
    data = ids.read(entry.folder / "comparison.json", entry.comparison)
    pair = ids.read(entry.folder / "paired.json", entry.pairs)
    if data["selection"] != pair["selection"] or pair["initial"] != paired.ORIGINAL:
        raise ValueError("Different blinded cohorts")
    selected = ids.read(entry.folder / "selected/manifest.json", pair["selection"])
    if (
        selected["tasks"].keys() != pair["tasks"].keys()
        or {s["key"] for s in data["systems"]} != pair["tasks"].keys()
        or data["summary"] != results.summary(data["systems"])
    ):
        raise ValueError("Changed scores or candidate pool")
    score = ids.read(entry.folder / "scores/manifest.json", data["scores"])
    study = controls.locked(entry.folder, score["predictions"])
    linkage = ids.read(entry.folder / "lock.json", score["lock"])
    if linkage["selection"] != data["selection"] or score["lock"] != data["lock"]:
        raise ValueError("Incompatible predictions")
    return Locked(entry, selected, data, study, pair)


def decisions(item, keys):
    coverage = item["scope"]["coverage"]["cited_all_bullets"]
    return {
        k: {
            "grade": decide.label(panel.candidate(item["models"][k]), coverage),
            "evidence": item["models"][k]["findings"] + item["hypotheses"][k],
        }
        for k in keys
    }


def reviewed(first: dict, second: dict):
    """Preserve the selection-independent denominator for the matched comparison."""
    initial = {t for t, v in first.items() if v["initial"]}
    if not initial or {t for t, v in second.items() if v["initial"]} != initial:
        raise ValueError("Different anonymous panels")
    out = {}
    for label in sorted(first.keys() | second.keys()):
        records = [x[label] for x in (first, second) if label in x]
        a = records[0]
        if any(
            any(
                v[k] != a[k] for k in ("strict", "previous", "challenge", "slot", "fit")
            )
            for v in records[1:]
        ):
            raise ValueError("Reference grades changed")
        out[label] = {
            **{
                k: a[k]
                for k in ("strict", "previous", "initial", "challenge", "slot", "fit")
            },
            **{
                tag: entry[label]["current"] if label in entry else None
                for tag, entry in zip(MODES, (first, second), strict=True)
            },
            "roles": {
                tag: entry.get(label, {}).get("roles", [])
                for tag, entry in zip(MODES, (first, second), strict=True)
            },
        }
    return out


def compare(left: Locked, right: Locked, a: dict, b: dict):
    key = a["key"]
    d = deltas.join(a, b)
    ix = {
        tag: h.pairs["tasks"][key] for tag, h in zip(MODES, (left, right), strict=True)
    }
    people = reviewed(ix["paired"]["review"], ix["direct"]["review"])
    previous = review.restored(left.src.folder, key)
    d["nominations"] = previous["reading"]["process"]
    d["initial_review"] = people
    for name, source, node in zip(MODES, (left, right), (a, b), strict=True):
        item = source.selection(key)
        if (
            node["scope"] != item["scope"]
            or len(item["models"]) != ix[name]["all"]["n"]
        ):
            raise ValueError("Different scope or denominator")
        grades = decisions(item, d["trials"])
        for k, v in grades.items():
            if k in node["trials"] and (
                v["grade"] != node["trials"][k]["current"]
                or v["evidence"] != node["trials"][k]["evidence"]
            ):
                raise ValueError("Incorrect scientific result")
            d["trials"][k][name] = v
        d["analysis"][name]["transitions"] = ix[name]["all"]
        d["analysis"][name]["combined_changes"] = ix[name]["fixed_pools"]["combined"]
    return d


def policies(systems: list[dict]):
    primary = {
        k.removesuffix("/primary")
        for k in systems[0]["table"]
        if k.endswith("/primary")
    }
    out = {}
    for arm in sorted(primary):
        rows = [s["table"][arm + "/primary"] for s in systems]
        out[arm] = {
            "systems": len(rows),
            "events": sum(len(s["validation"]) for s in systems),
            "support": sum(c["supported"] for c in rows),
            "loss": fmean(c["loss"] for c in rows),
            "validation": fmean(c["validation"] for c in rows),
            "fallbacks": sum(c["fallbacks"] for c in rows),
            "checked": sum(c["solver_count"] for c in rows),
            "max_sd": max(
                (c["solver_max"] for c in rows if c["solver_max"] is not None),
                default=None,
            ),
        }
    return out


def build(left: Locked, right: Locked):
    if left.scores["training"] != right.scores["training"]:
        raise ValueError("Different training ledger")
    first, second = left.designs, right.designs

    def stimulus(rows):
        return [
            {
                k: r[k]
                for k in (
                    "panel",
                    "identifier",
                    "citation",
                    "aliases",
                    "statement",
                    "probe",
                )
            }
            for r in rows
        ]

    if first["external"] != second["external"] or stimulus(first["rows"]) != stimulus(
        second["rows"]
    ):
        raise ValueError("Different stimuli")
    systems = [
        compare(left, right, a, b)
        for a, b in zip(left.scores["systems"], right.scores["systems"], strict=True)
    ]
    return {
        "training": left.scores["training"],
        "systems": systems,
        "policies": policies(systems),
        "score_count": sum(len(s["events"]) for s in systems),
        "readers": {
            tag: {
                "comparison": study.src.comparison,
                "paired": study.src.pairs,
                "predictions": ids.read(
                    study.src.folder / "scores/manifest.json", study.scores["scores"]
                )["predictions"],
                "public": study.designs[ids.DIGEST],
                "selection": study.scores["selection"],
                "validation": study.scores["scores"],
                "ablation": deltas.contrast(study.scores["systems"]),
                "arms": study.scores["summary"],
            }
            for tag, study in zip(MODES, (left, right), strict=True)
        },
    }
