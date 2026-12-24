"""Allocate at most one training fit per hypothesis. Report failures explicitly."""

from __future__ import annotations

import re
from collections import Counter
from statistics import fmean

from autoformalism.staged_topology import content_hash
from scripts.latent_predictions import signatures

from . import balance, balance_models, catalog, certificate, evidence, score

SOURCES = ("deterministic", "qwen")


def cost(spec: dict) -> tuple[int, int]:
    """Count changed maps and stages first, then arithmetic operators."""
    defaults = {
        "drive": "v",
        "direct": "0",
        "stages": "one",
        "speed": "1",
        "readout": "v",
        "loss": "v",
    }
    size = sum(val.replace(" ", "") != defaults[k] for k, val in spec.items())
    operations = sum(len(re.findall(r"\*\*|[-+*/]", v)) for v in spec.values())
    return size, operations


def menus(db: dict, loss: dict) -> tuple[dict, dict]:
    """Read only prior certified mathematical proposals, independently of scores."""
    bank = certificate.original()
    original = [(k, signatures.signature(k)) for k in bank]
    deterministic = []
    for _, spec, family, pred in certificate.menu():
        if spec in bank.values():
            continue
        key = "law_" + content_hash(family.key())[:20]
        deterministic.append((key, pred))
        bank[key] = spec
    qwen = {}
    for k in catalog.choices(db, catalog.BOTH):
        if k in signatures.OPERATORS:
            continue
        f = certificate.compile_family(db["library"][k])
        if k != "law_" + content_hash(f.key())[:20]:
            raise ValueError("Wrong law identifier")
        bank[k] = db["library"][k]
        qwen[k] = certificate.prediction(f)
    for item in loss["offers"]:
        for arm, offer in item["checks"].items():
            if not (k := offer.get("id")):
                continue
            claim = db["slots"][item["slot"]]["claim"]
            f = balance.parse(loss["library"][k])
            if (
                "balance_" + balance_models.formula_key(f)[:20] != k
                or balance.assess(claim, f)["status"] != "certified"
            ):
                raise ValueError("Uncertified nonlinear law")
            bank[k] = loss["library"][k]
            if arm != "control":
                qwen[k] = claim
    for word in (certificate.TWICE, certificate.LESS):
        pred = {"onset": "flat_tangent", "doubling": word, "after": "declining"}
        spec = balance.witness(pred)
        tag = "balance_" + balance_models.formula_key(balance.parse(spec))[:20]
        bank[tag] = spec
        deterministic.append((tag, pred))

    def rank(item):
        k = item[0]
        return (*cost(bank[k]), k)

    first = sorted(original, key=rank)
    return bank, {
        "qwen": first + sorted(qwen.items(), key=rank),
        "deterministic": first + deterministic,
    }


def assign(db: dict, loss: dict, trials: list) -> dict:
    """Compile the new blocks, never filling a missing or unsupported slot."""
    bank, menu = menus(db, loss)
    groups = {role: [] for role in set(db["mapping"].values())}
    chosen = set()
    for row in trials:
        if row["prior"]:
            continue
        for key, choices in menu.items():
            ids = []
            for side in "AB":
                claim = row["pair"].get(side)
                name = None
                if claim is not None:
                    name = next(
                        (k for k, p in choices if certificate.matches(claim, p)), None
                    )
                    if name:
                        chosen.add(name)
                ids.append(name)
            groups[row["role"]].append(
                {
                    "source": key,
                    "arm": row["arm"],
                    "seed": row["seed"],
                    "mode": row["mode"],
                    "slots": ids,
                }
            )
    return {
        "groups": groups,
        "library": {k: bank[k] for k in sorted(chosen - signatures.OPERATORS.keys())},
    }


def select(options: list, metrics: dict, old: str | None) -> list:
    """Retain an earlier candidate on a tie. Rank without validation access."""
    if old != evidence.choose(metrics, list(signatures.OPERATORS)):
        raise ValueError("Baseline changed")

    def update(a, b):
        if not b or not evidence.choose(metrics, [b]):
            return a
        if not a or metrics[b]["nmse"] < metrics[a]["nmse"] - 1e-12:
            return b
        return a

    out = []
    for record in options:
        a, b = record["slots"]
        v = update(None, a)
        protected = update(old, a)
        out.append(
            record
            | {
                "first": v,
                "either": update(v, b),
                "base": old,
                "plus_one": protected,
                "plus_two": update(protected, b),
            }
        )
    return out


def summarize(panels: dict) -> dict:
    """Both incremental comparisons and absolute availability are necessary."""
    rows = [(k, d, rec) for k, d in panels.items() for rec in d["choices"]]

    def compare(entries, a, b):
        result = {}
        for split in ("train", "val"):
            counts = Counter()
            values = []
            for _, d, r in entries:
                z = score.compare(d[split], r[a], r[b])
                counts[z.get("practical", z["status"])] += 1
                if "base" in z:
                    values.append(z)
            result[split] = {
                "counts": dict(counts),
                "n": len(values),
                "means": [fmean(t[f] for t in values) for f in ("base", "value")]
                if values
                else [],
            }
        changed = [k for k, _, r in entries if r[a] != r[b]]
        return result | {"changed": len(changed), "graphs": sorted(set(changed))}

    def stats(entries):
        return {
            "n": len(entries),
            "attempts": sum(
                sum(k is not None for k in t["slots"]) for _, _, t in entries
            ),
            "unique": len({(k, x) for k, _, t in entries for x in t["slots"] if x}),
            "first": sum(bool(t["first"]) for _, _, t in entries),
            "either": sum(bool(t["either"]) for _, _, t in entries),
            "slots": compare([t for t in entries if t[2]["first"]], "first", "either"),
            "incumbent": compare(entries, "base", "plus_two"),
            "second": compare(entries, "plus_one", "plus_two"),
        }

    groups = {(d["extra"], t["source"], t["arm"]) for _, d, t in rows}
    result = {"frozen": {}, "additional": {}}
    for ex, source, arm in sorted(groups):
        bucket = result["additional" if ex else "frozen"].setdefault(source, {})
        bucket[arm] = stats(
            [
                (k, d, t)
                for k, d, t in rows
                if (d["extra"], t["source"], t["arm"]) == (ex, source, arm)
            ]
        )
    return result
