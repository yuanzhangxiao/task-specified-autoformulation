"""Matched pairs from one competing, one neutral or two independent requests."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import worker
from scripts.latent_predictions import first, signatures

from . import delivery

PROTOCOL = ids.PROJECT / "docs/PHASE_C_HYPOTHESIS_EXPANSION_PAIRS.md"
CONDITIONS = ("competing", "two", "independent")
SEEDS = range(100, 106)
MODES = ("primary", "direct")


def neutral(packet: dict, single: bool = False) -> dict:
    """Remove the explicit competition treatment. Keep all physical questions."""
    src, view = packet["messages"]
    if src["content"] != first.PROMPT:
        raise ValueError("Unexpected original instruction")
    text = first.PROMPT.replace(
        "TWO competing explanations", "TWO explanations"
    ).replace(" Aim for at least\none different prediction.", "")
    if "competing" in text or "different prediction" in text:
        raise ValueError("Incomplete treatment")
    schema = packet["schema"]
    if single:
        text = (
            text.replace("TWO explanations", "ONE explanation")
            .replace("explaining each response", "explaining the response")
            .replace("For each explanation, predict", "For the explanation, predict")
        )
        schema = schema | {
            "properties": {"A": schema["properties"]["A"]},
            "required": ["A"],
        }
    return {"messages": [src | {"content": text}, view], "schema": schema}


def generate(spec: dict, saved: dict):
    """Identify the historical blocks separately. Never regenerate a completed row."""
    jobs = {}
    blocks = []
    for mode in MODES:
        for seed in SEEDS:
            name = "paired-direct" if mode == "direct" else f"paired-{seed // 2 * 2}"
            job = jobs.setdefault(name, [])
            for i, (key, packet) in enumerate(sorted(spec["packets"].items())):
                if worker.digest(packet) != key:
                    raise ValueError("Altered packet")
                prior = [
                    v for v in saved[key] if (v["mode"], v["seed"]) == (mode, seed)
                ]
                if len(prior) != int(seed < 102):
                    raise ValueError("Missing or extra cached block")
                calls = {}
                rows = {
                    "competing": []
                    if prior
                    else [delivery.request(packet, seed, mode, "latent_hypotheses")],
                    "two": [
                        delivery.request(
                            neutral(packet), seed, mode, "latent_hypotheses"
                        )
                    ],
                    "independent": [
                        delivery.request(
                            neutral(packet, True),
                            v,
                            mode,
                            "latent_hypotheses",
                            worker.BUDGET // 2,
                        )
                        for v in (seed, seed + 10000)
                    ],
                }
                start = (i + seed + MODES.index(mode)) % 3
                for arm in CONDITIONS[start:] + CONDITIONS[:start]:
                    job.extend(rows[arm])
                    calls[arm] = [worker.digest(r) for r in rows[arm]]
                blocks.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "role": key,
                        "prior": bool(prior),
                        "calls": calls,
                    }
                )
    return {k: delivery.plan(v, PROTOCOL) for k, v in jobs.items()}, blocks


def read_arm(packet: dict, arm: str, keys: list, cached: dict) -> dict:
    """Retain any valid single when its independent partner fails."""
    independent = arm == "independent"
    if len(keys) != (2 if independent else 1):
        raise ValueError("Wrong number of slots")
    statuses = []
    pair = {}
    costs = []
    schema = (neutral(packet, True) if independent else packet)["schema"]
    for j, k in enumerate(keys):
        rec = cached[k]
        status, info = first.parse(rec, schema)
        costs.append(delivery.cost(rec))
        statuses.append(status)
        if status == "valid":
            if independent:
                pair["AB"[j]] = info["A"]
            else:
                pair = info
    return {
        "status": next((s for s in statuses if s != "valid"), "valid"),
        "pair": pair,
        "statuses": statuses,
        "costs": costs,
    }


def audit(spec: dict, saved: dict, blocks: list, cache: dict) -> list:
    rows = []
    for b in blocks:
        key = b["role"]
        row = {k: b[k] for k in ("role", "mode", "seed", "prior")}
        for arm, keys in b["calls"].items():
            if arm == "competing" and b["prior"]:
                (v,) = [
                    v
                    for v in saved[key]
                    if (v["mode"], v["seed"]) == (b["mode"], b["seed"])
                ]
                value = {
                    "pair": v["pair"],
                    "status": v["status"],
                    "statuses": [v["status"]],
                    "costs": [
                        {col: v[col] for col in ("seconds", "tokens", "receipt")}
                    ],
                }
            else:
                value = read_arm(spec["packets"][key], arm, keys, cache)
            row[arm] = value | {"check": signatures.classify(value)}
        rows.append(row)
    return rows


def run(folder: Path, prev: Path, pin: str, cmd: str, expected: str | None) -> str:
    spec, mapping, saved = delivery.prior(prev, pin)
    jobs, blocks = generate(spec, saved)
    seal = delivery.manifest(
        folder,
        "comparison",
        jobs,
        {
            "original": pin,
            "mapping": mapping,
            "blocks": blocks,
            "source": ids.sha(Path(__file__)),
            "logic": ids.sha(Path(signatures.__file__)),
        },
    )
    if cmd == "build":
        return seal
    if seal != expected:
        raise ValueError("Wrong comparison seal")
    rows = audit(spec, saved, blocks, delivery.responses(folder, jobs))
    return ids.write(folder / "comparison.json", {"plan": seal, "rows": rows})[
        ids.DIGEST
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("build", "audit"))
    p.add_argument("folder", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("original")
    p.add_argument("--sealed")
    a = p.parse_args()
    print(run(a.folder, a.previous, a.original, a.cmd, a.sealed))
