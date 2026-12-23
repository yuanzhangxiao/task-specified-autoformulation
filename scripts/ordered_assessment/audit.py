"""Post-lock analysis only. This file is never imported by the inference code."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json

from . import bank, challenge, exchange, metrics, storage, transfer

RECEIPTS = "599d6e99d4c316e58af725cabfad2f7d40dab2a2e9a88132663d12203e7f22f7"


def receipts():
    return storage.read(
        storage.FILE.with_name("phase_c_ordered_receipts_v1.json"), RECEIPTS
    )


@dataclass(frozen=True)
class Panel:
    folder: Path
    members: dict
    issued: dict
    details: dict
    truth: dict
    scores: dict
    designs: list

    def packet(self, key):
        return storage.read(self.folder / "public" / (key + ".json"), self.members[key])


def verified(root: Path, folder: Path, phase: str) -> Panel:
    """A complete original submission must be matched before any access to truth."""
    cfg = receipts()[phase]
    route = transfer if phase == "blind" else challenge
    public = route.roster(folder, cfg["protocol"], cfg["manifest"])
    transfer_root = root / phase
    locked = ids.read(transfer_root / "issued.json", cfg["issued"])
    details = ids.read(transfer_root / "assessed.json", cfg["assessed"])
    answer = storage.read(transfer_root / "submission.json", cfg["submission"])
    receipt = storage.read(folder / "scored" / "summary.json", cfg["scores"])
    lock = {k: cfg[k] for k in ("submission", "protocol", "manifest")}
    if (
        read_json(folder / "private" / "lock.json") != lock
        or receipt["lock"] != lock
        or details["issued"] != cfg["issued"]
        or details["submission"] != cfg["submission"]
        or storage.read(folder / "private" / "submission.json", cfg["submission"])
        != answer
    ):
        raise ValueError("Exchange digests do not match")
    rows = details["rows"]
    reconstructed = (
        {k: v["submission"] for k, v in rows.items()}
        if phase == "blind"
        else challenge.answers(rows, exchange.settings())
    )
    if (
        answer != reconstructed
        or rows.keys() != public.keys()
        or locked["rows"].keys() != rows.keys()
    ):
        raise ValueError("Not the original sealed replies")
    reg = storage.read(folder / "protocol.json", cfg["protocol"])
    truth = storage.read(folder / "private" / "truth.json", reg["truth"])
    design = storage.read(folder / "private" / "registration.json", reg["registration"])
    if truth.keys() != public.keys():
        raise ValueError("Incomplete truth")
    return Panel(
        folder, public, locked["rows"], rows, truth, receipt, design["designs"]
    )


def verify_table(table: dict, expected: dict):
    """Independent reconstruction from a 3 x 3 matrix of truth by depth."""
    a = table["primary"]
    if (
        a["count"] != expected["packets"]
        or a["count"] - a["false"]["k"] != expected["inclusion"]["count"]
    ):
        raise ValueError("Truth retention differs")
    for mine, theirs in (
        ("false_n", "wrongful_ban_challenge"),
        ("wrong_memory", "false_memory"),
        ("ban_power", "false_ban_power"),
        ("effect_included", "false_ban_power_with_inclusion"),
        ("memory_power", "memory_power"),
        ("single", "singleton"),
        ("memory_given_call", "correct_given_singleton"),
    ):
        left, right = a[mine], expected[theirs]
        if (left["k"], left["n"]) != (right["count"], right["total"]):
            raise ValueError(f"Disagreement about {mine}")
    if "diagnostics" in table:
        d = table["diagnostics"]
        if d["disclosure"]["k"] != expected["issued"]["count"]:
            raise ValueError("Disclosure count mismatch")
        if d["disclosed"]:
            p = d["disclosed"]
            if abs(p["brier"] - expected["brier_issued"]) > 1e-11 or any(
                abs(
                    p["curves"][k]["binary_brier"]
                    - expected["clauses"][k]["binary_brier_issued"]
                )
                > 1e-11
                for k in bank.CLASSES
            ):
                raise ValueError("Brier calculation mismatch")
    elif expected["issued"]["count"]:
        raise ValueError("Unexpected probability disclosure")


def blind(panel):
    rows = []
    pairs = defaultdict(list)
    for key, meta in panel.truth.items():
        r = panel.details[key]
        issued = r["submission"]["prob"]
        if r["submission"]["keep"] != list(
            bank.CLASSES[r["decisions"]["ordered"] :]
        ) or issued != (None if r["withhold"] else r["raw"]):
            raise ValueError("Decision or withholding rule changed")
        row = {
            **r,
            **meta,
            "id": key,
            "block": key if meta["pair"] is None else meta["pair"],
        }
        if meta["pair"] is not None:
            pairs[meta["pair"]].append(row)
        rows.append(row)
    good = 0
    for group in pairs.values():
        labels = {r["label"] for r in group}
        if len(labels) != 2 or len(group) != 2:
            raise ValueError("Different pair roster")
        if all(labels <= set(r["submission"]["keep"]) for r in group):
            good += 1
    counts = panel.scores["indistinguishable"]["both_labels_on_both_members"]
    if (counts["count"], counts["total"]) != (good, len(pairs)):
        raise ValueError("Different aliases")
    report = {"pairs": counts}

    def check(data, original):
        table = metrics.summary(
            data, "ordered", ("ordinary", "energy", "posterior"), cfg=storage.settings()
        )
        verify_table(table, original)
        return table

    report["overall"] = check(rows, panel.scores["all"])
    for k in ("stratum", "family", "support", "label"):
        report[k] = {
            name: check([r for r in rows if r[k] == name], v)
            for name, v in panel.scores["by_" + k].items()
        }
    return report, rows


def robust(panel):
    cfg = exchange.settings()
    primary, controls = cfg["primary"], cfg["comparisons"]
    methods = [primary, *controls]
    groups = defaultdict(list)
    rows = []
    for key, meta in panel.truth.items():
        r = panel.details[key]
        row = {**meta, "id": key, "decisions": {k: r[k] for k in methods}}
        rows.append(row)
        groups["all", "all"].append(row)
        groups[
            "assumption", "exchangeable" if meta["exchangeable"] else "violation"
        ].append(row)
        for k in ("noise", "family", "stratum", "label"):
            groups[k, meta[k]].append(row)
        for k in ("label", "stratum"):
            groups["noise_" + k, meta["noise"] + "/" + meta[k]].append(row)
    report = defaultdict(dict)
    if len({r["block"] for r in rows}) != panel.scores["blocks"]:
        raise ValueError("Different independent block count")
    for (kind, key), records in groups.items():
        comparison = metrics.summary(records, primary, controls)
        for method in methods:
            ref = panel.scores["methods"][method]
            table = (
                comparison
                if method == primary
                else {"primary": comparison["controls"][method]["outcome"]}
            )
            verify_table(table, ref["all"] if kind == "all" else ref["by_" + kind][key])
        report[kind][key] = comparison
    return dict(report), rows


def opportunities(root: Path):
    reg = receipts()
    design = ids.read(root / "design" / "opportunities.json", reg["opportunities"])
    if design["method"] != reg["method"]:
        raise ValueError("Different training roster")
    data = design["tasks"]
    grouped = {}

    def table(rows):
        pairs = [d for v in rows for d in v["designs"]]
        return {
            "tasks": len(rows),
            "pairs": len(pairs),
            "events": sum(v["events"] for v in rows),
            "current": sum(bool(d["current"]) for d in pairs),
            "history": sum(bool(d["history"]) for d in pairs),
            "both": sum(bool(d["current"] and d["history"]) for d in pairs),
            "any": sum(bool(d["current"] or d["history"]) for d in pairs),
            "group": sum(d["permutations"] >= 40 for d in pairs),
            "lag_group": sum(d["history_permutations"] >= 40 for d in pairs),
            "noise_unspecified": sum(
                v["observation_error"] == "unspecified" for v in rows
            ),
        }

    for item in data.values():
        prior = grouped.setdefault(item["panel"], item)
        if table([item]) != table([prior]) or item["prob"] is not None:
            raise ValueError("Unexpected alias or probabilities")
    return {
        "presentations": table(list(data.values())),
        "panels": table(list(grouped.values())),
        "rows": data,
    }


def transitions(first, second):
    """Describe the two decisions independently of any comparison chosen afterwards."""
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape or not np.isin([a, b], [0, 1, 2]).all():
        raise ValueError("Invalid ordered decisions")
    return np.bincount(a * 3 + b, minlength=9).reshape(3, 3).tolist()
