"""Diagnose dependence on the sign convention of unanchored hidden coordinates."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import admission, ledger


def possibilities(finding: dict, fixed: frozenset[str] = frozenset()) -> dict:
    """Exact range of ONE presence check under diagonal sign changes.

    The measured endpoint is fixed. Every sign inside the suffix cancels
    twice, except for the sign of its first latent. Multiple paths through
    that same first state must therefore flip together.
    """
    kind = finding["kind"]
    p = finding["target"]
    expected = finding["expected"]
    if (
        kind not in admission.RETURN
        or finding["source"] != p
        or expected != ("-" if kind == "inhibitory_return" else "+")
    ):
        raise ValueError("Expected a signed return to the same measured state")
    signed = defaultdict(set)
    unresolved = False
    for route in finding["routes"]:
        path, tail, value = route["path"], route["signed_part"], route["polarity"]
        if (
            len(tail) < 2
            or len(path) <= len(tail)
            or path[0] != p
            or tail[-1] != p
            or path[-len(tail) :] != tail
            or p in path[1:-1]
            or tail[0] == p
        ):
            raise ValueError("Invalid route or signed suffix")
        if value in ("+", "-"):
            signed[tail[0]].add(value)
        elif value in ("inactive", "mixed"):
            unresolved = True
        else:
            raise ValueError("Unrecognized path sign")
    present = "consistent"
    absent = "unresolved" if unresolved else "conflict"
    active = any(expected in choices for choices in signed.values())
    observed = present if active else absent
    if finding["presence"] != observed:
        raise ValueError("Sign summary disagrees with the frozen equation check")
    forced = any(
        len(choices) == 2 or (z in fixed and expected in choices)
        for z, choices in signed.items()
    )
    possible = any(
        z not in fixed or expected in choices for z, choices in signed.items()
    )
    # Supply a concrete sign change when the grade is contingent.
    changes = []
    if possible and not forced:
        if active:
            changes = sorted(z for z, c in signed.items() if expected in c)
        else:
            changes = [min(z for z in signed if z not in fixed)]
    return {
        "original": observed,
        "alternative": (absent if active else present) if changes else observed,
        "flip": changes,
    }


def inspect(item: dict):
    """Track parameter slots separately from individual scientific propositions."""
    affected = 0
    with_return = 0
    checked = 0
    changed = 0
    chosen = item["choices"]["combined/primary"]["key"]
    examples = []
    for tag, model in item["models"].items():
        states = []
        for f in model["findings"]:
            if f["kind"] not in admission.RETURN:
                continue
            result = possibilities(f)
            states.append(bool(result["flip"]))
            if tag == chosen:
                examples.append(
                    {
                        **{
                            k: f[k]
                            for k in (
                                "kind",
                                "citation",
                                "source",
                                "target",
                                "role",
                                "routes",
                            )
                        },
                        **result,
                    }
                )
        with_return += bool(states)
        checked += len(states)
        affected += any(states)
        changed += sum(states)
    return {
        "n": len(item["models"]),
        "with_return": with_return,
        "affected": affected,
        "checked": checked,
        "changed": changed,
        "selected": chosen,
        "examples": examples,
    }


def reader(folder: Path, selector: str, expected: dict):
    manifest = ids.read(folder / "selected/manifest.json", selector)
    if not expected or expected.keys() != manifest["tasks"].keys():
        raise ValueError("Different system panel")
    results = {}
    for key, pin in manifest["tasks"].items():
        item = ids.read(folder / "selected" / key / "selection.json", pin)
        outcome = inspect(item)
        if item["key"] != key or (outcome["n"], outcome["selected"]) != expected[key]:
            raise ValueError("Different fixed candidates")
        results[key] = outcome
    summary = {
        k: sum(r[k] for r in results.values())
        for k in ("n", "with_return", "affected", "checked", "changed")
    }
    return {"tasks": results, "summary": summary}


def run(first: Path, second: Path, pin: str):
    reviewed = ids.read(first / "audit.json", pin)
    results = {}
    for mode, folder, prefix in zip(
        ledger.MODES, (first, second), ("", "direct_"), strict=True
    ):
        expected = {
            s["key"]: (
                s["analysis"][mode]["transitions"]["n"],
                s["table"][prefix + "combined/primary"]["key"],
            )
            for s in reviewed["systems"]
        }
        results[mode] = reader(folder, reviewed["readers"][mode]["selection"], expected)
    return ids.write(
        first / "orientation.json",
        {"source": ids.sha(Path(__file__)), "review": pin, "results": results},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("first", type=Path)
    cli.add_argument("second", type=Path)
    cli.add_argument("review")
    args = cli.parse_args()
    out = run(args.first, args.second, args.review)
    for m, x in out["results"].items():
        print(m, x["summary"])
    print(out[ids.DIGEST])
