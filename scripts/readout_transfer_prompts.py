"""Build paired numeric and GPT-OSS proposal slots from sealed training screens."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from autoformalism.research import readout_terms as grammar
from scripts import prompt_20b_transport as api
from scripts import readout_transfer_screen as screen

f = screen.f
d = screen.d
SLOTS = ("one", "two", "three")
SYSTEM = (
    "You are a scientific critic and equation proposer. Use only the supplied "
    "training evidence. Critique the current disposal response and propose three "
    "distinct complete replacements for its list of terms. Keep upstream paths "
    "fixed. Address systematic errors across both fits, preserve good events "
    "and the initial ordering, and retain positive delayed insulin action. "
    "The runtime refits all gains and the delay for each list. For EACH list "
    "use at least one new term beyond the original menu of individual signals "
    "and H times a single non-H signal. Use signal identifiers exactly. "
    "Do not output code or fitted coefficients. "
    + grammar.FUNCTION_RULES
    + " Give one short sentence per prose field. For each alternative, explain "
    "its rationale, predict one observable improvement and name one behavior to "
    "protect. A numerical improvement alone does not establish a mechanism."
)


def _object(fields: dict) -> dict:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def schema() -> dict:
    text = {"type": "string"}
    option = _object(
        {
            "rationale": text,
            "terms": {"type": "array", "minItems": 1, "maxItems": 3, "items": text},
            "prediction": text,
            "protect": text,
        }
    )
    return _object({"critique": text, **dict.fromkeys(SLOTS, option)})


def alias(k: str) -> str:
    return "H" if k == d.LAG else k


def deterministic(terms: list[list[str]]) -> list[list[str]]:
    """Square one original factor at a time in the preregistered order."""
    atoms = [[alias(k) for k in term] for term in terms]
    result = []
    for lag in (False, True):
        for i, term in enumerate(atoms):
            for signal in term:
                if (signal == "H") == lag:
                    result.append(
                        [
                            "*".join(a + ([signal] if j == i else []))
                            for j, a in enumerate(atoms)
                        ]
                    )
    return result[: len(SLOTS)]


def _discrepancies(case, shot, table, key, review):
    """Pair the largest errors with the normalized regressors at those times."""
    (e, params, _, _), ctx, *_ = screen.branch(case, shot)
    row = table["ordered"][key]
    _, data = next(d._simulations(e, ctx, params, [], [row["tau"]], table["initial"]))
    scales = table["scales"]
    examples = []
    for j, curve in enumerate(review["curves"]):
        if curve["trajectory_id"] != table["ids"][j]:
            raise ValueError("Unmatched training event")
        y = np.asarray(curve["observed"]["U"])
        p = np.asarray(curve["predicted"]["U"])
        peak = int(np.argmax(np.abs(p[1:] - y[1:]))) + 1
        indices = sorted({0, peak, len(y) - 1})
        examples.append(
            {
                "id": curve["trajectory_id"],
                "nmse": round(row["per_event"][j], 7),
                "samples": [
                    [
                        curve["time"][i],
                        *[
                            round(float(v), 5)
                            for v in (
                                y[i],
                                p[i],
                                data[ctx.offset][j * len(y) + i],
                                *(
                                    data[k][j * len(y) + i] / scales[k]
                                    for k in sorted(scales)
                                ),
                            )
                        ],
                    ]
                    for i in indices
                ],
            }
        )
    if len(examples) != len(table["ids"]):
        raise ValueError("Missing independent replay")
    return {
        "columns": [
            "minute",
            "observed_U",
            "predicted_U",
            "Uii",
            *map(alias, sorted(scales)),
        ],
        "tau": row["tau"],
        "intercept_then_gains": row["gains"],
        "nmse": row["nmse"],
        "events": examples,
    }


def packet(case, shots, parent, tables):
    """Include all fitting events, without withheld histories or other parents."""
    key = parent["common"]["key"]
    contract = case[0][0]
    scales = tables[0]["scales"]
    ctx = {
        "requirements": [r["text"] for r in contract["requirements"]],
        "roles": {
            k: contract["descriptions"][k]
            for k in sorted((scales.keys() - {d.LAG}) | {"U", "Uii", "I"})
        },
        "allowed_signals": sorted(map(alias, scales)),
        "model": (
            "U = Uii + intercept + sum(gain_j * term_j). Intercept and gains "
            "are nonnegative. H follows delayed insulin, tau*dH/dt = I/SD(I)-H, "
            "with common median starting level. Other signals are divided by "
            "training RMS. Gp is simulated. Other supplied inputs are fixed. "
            "Samples show start, largest absolute post-start error, and end. "
            "Initial U must separate different observed starting levels by "
            "at least half their observed gaps in the same direction."
        ),
        "current_terms": [
            "*".join(map(alias, t)) for t in tables[0]["ordered"][key]["terms"]
        ],
        "fits": [
            _discrepancies(
                case, shots[start], table, key, parent["common"]["starts"][start]
            )
            for start, table in zip(f.STARTS, tables, strict=True)
        ],
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    ctx, sort_keys=True, separators=(",", ":"), allow_nan=False
                ),
            },
        ],
        "schema": schema(),
    }


def stage(root: Path):
    """Recompute and bind both arms before any inference or parsing of replies."""
    cases, shots, summary, results = screen.load(root)
    parents = {}
    requests = {}
    for index, name in enumerate(screen.upstream.PARENTS):
        parent = summary["parents"][name]
        common = parent.get("common", {})
        key = common.get("key")
        if not key or not all(common["starts"][s]["curves"] for s in f.STARTS):
            parents[name] = {"skip": "No paired replay of the ordered anchor"}
            continue
        tables = screen.screens(results, name, "common")
        terms = tables[0]["ordered"][key]["terms"]
        label = f"e{index:02d}"
        requests[label] = packet(cases[name], shots[name], parent, tables)
        parents[name] = {
            "request": label,
            "signals": sorted(set(tables[0]["scales"]) - {d.LAG}),
            "deterministic": deterministic(terms),
        }
    manifest = (
        api.prepare(root / "gpu", requests, keep_order=True) if requests else None
    )
    with f._lock(root):
        return f.sealed_write(
            root / "requests.json",
            {
                "screen": summary["artifact_sha256"],
                "code": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (
                        Path(__file__),
                        Path(grammar.__file__),
                        Path(api.__file__),
                    )
                },
                "manifest": f.content_hash(manifest),
                "parents": parents,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=screen.ROOT)
    print(stage(cli.parse_args().root)["parents"])
