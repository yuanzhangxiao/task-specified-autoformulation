"""Recode saved answers consistently to probe the deterministic repairs alone."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import grounded_reader as reader
from autoformalism.staged_topology import content_hash
from scripts import run_grounded_reader as run


def _translate(value, mapping: dict[str, str]):
    """Relabel whole identifiers and permute mapping keys, preserving list order."""
    if isinstance(value, dict):
        return {
            _translate(k, mapping): _translate(v, mapping)
            for k, v in reversed(list(value.items()))
        }
    if isinstance(value, list):
        return [_translate(item, mapping) for item in value]
    if isinstance(value, str):
        return re.sub(r"\b\w+\b", lambda m: mapping.get(m[0], m[0]), value)
    return value


def check(text: str, rows: list[dict], base: dict) -> dict[str, bool]:
    """Require identical decisions after reversing the symbol translation."""
    data = reader.clauses._context(text, rows)
    names = sorted(name for group in data["channels"].values() for name in group)
    aliases = {name: f"quantity{i}" for i, name in enumerate(reversed(names))}
    shifted = {k: f"L{int(k[1:]) + 1}" for k in data["lines"]}
    if set(aliases) & shifted.keys() or any(v in text for v in aliases.values()):
        raise ValueError("Transformation would collide with existing text")
    initial = reader.repair(text, rows, base)[:2]
    cases = {
        "order": {},
        "names": aliases,
        "heading": shifted,
        "joint": aliases | shifted,
    }
    result = {}
    for case, mapping in cases.items():
        prompt = _translate(text, mapping)
        if "L1" in mapping:
            prompt = "Technical note.\n\n" + prompt
        observed = reader.repair(
            prompt, _translate(rows, mapping), _translate(base, mapping)
        )
        result[case] = observed[:2] == tuple(_translate(x, mapping) for x in initial)
    return result


def run_check(root: Path) -> dict:
    """Record all failures and do not modify the input corpus."""
    cases, base, _ = run.load()
    return sealed_write(
        root / "invariance-check.json",
        {
            "base": content_hash(base),
            "prompts": content_hash({k: text for k, (_, text, _) in cases.items()}),
            "tasks": {
                k: check(text, rows, base[k]) for k, (_, text, rows) in cases.items()
            },
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    results = run_check(cli.parse_args().root)["tasks"]
    print(
        {
            name: sum(r[name] for r in results.values())
            for name in next(iter(results.values()))
        }
    )
    if not all(all(row.values()) for row in results.values()):
        raise SystemExit("Decisions changed under a consistent recoding")
