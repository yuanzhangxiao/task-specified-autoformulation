"""Factorial training replay of D-33 and its three-stage meal revision.

A duplicate downstream system reads the same simulated insulin at *every*
RK4 stage but cannot feed back into it. Compare against changing the actual
equations in the loop. The hybrids are diagnostics, never eligible candidates.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
from copy import deepcopy
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as tf
from scripts import run_double_peak as pilot

ROOT = Path("output/orion-cascade-coupling-20261214")
SOURCE = "bdf50fc8f8032c676d72670704c6fef2b9bd51d953c1ac92f3069224a1d73c43"
BLOCKS = ("insulin", "memory", "glucose", "disposal")
TARGETS = ("Gp", "I", "U")
COPY = {"Gp": "parallelGp", "U": "parallelU", "autoM0": "parallelM"}


def parallel(spec: dict) -> tuple[dict, dict, dict]:
    """Copy the three downstream equations and their parameter names."""
    g, f = deepcopy(spec["graph"]), deepcopy(spec["formula"])
    parser = RestrictedParser()
    nodes = {key: parser.parse(f["equations"][key], location=key) for key in COPY}
    params = set(f["parameters"])
    blocks = {key: sorted(tree.symbols & params) for key, tree in nodes.items()}
    downstream = set.union(*(set(x) for x in blocks.values()))
    used = set().union(
        *(
            parser.parse(eq, location=k).symbols
            for k, eq in f["equations"].items()
            if k not in COPY
        )
    )
    if (
        sum(map(len, blocks.values())) != len(downstream)
        or used & downstream
        or "U" in set().union(*g["sources"].values())
        or set(g["sources"]["autoM0"]) != {"autoM0", "I"}
        or parser.parse(f["initializers"]["autoM0"], location="init").symbols != {"I"}
        or f["initializers"].keys() & COPY.keys() != {"autoM0"}
        or g["initializers"]["autoM0"]["state_initials"]
        or g["initializers"]["Gp"] != {"mode": "observed_initial", "channel": "Gp"}
    ):
        raise ValueError("Expected separate downstream coefficients and fixed initials")
    rename = COPY | {k: "parallel" + k for k in downstream}
    if set(rename.values()) & (params | g["variable_types"].keys()):
        raise ValueError("Copy name collision")
    f["parameters"].update({rename[k]: f["parameters"][k] for k in downstream})
    for key, tree in nodes.items():
        dst = COPY[key]
        g["variable_types"][dst] = g["variable_types"][key]
        g["sources"][dst] = sorted(COPY.get(n, n) for n in g["sources"][key])
        if key in g["initializers"]:
            g["initializers"][dst] = deepcopy(g["initializers"][key])
        for node in ast.walk(tree.tree):
            if isinstance(node, ast.Name):
                node.id = rename.get(node.id, node.id)
        f["equations"][dst] = ast.unparse(tree.tree)
    f["initializers"][COPY["autoM0"]] = f["initializers"]["autoM0"]
    return (
        g,
        tf.validate_formula(g, f),
        dict(
            zip(
                BLOCKS,
                [
                    sorted(params - downstream),
                    blocks["autoM0"],
                    blocks["Gp"],
                    blocks["U"],
                ],
                strict=True,
            )
        ),
    )


def vector(
    keys: list, blocks: dict, parameters: tuple, code: str, coupled: bool
) -> np.ndarray:
    """Switch a block to the revised endpoint when its corresponding bit is 1."""
    if len(code) != len(BLOCKS) or not set(code) <= {"0", "1"}:
        raise ValueError("Invalid switch code")
    bits = [int(i) for i in code]
    switched = {
        k: parameters[bit][k]
        for bit, b in zip(bits, BLOCKS, strict=True)
        for k in blocks[b]
    }
    source = switched if coupled else parameters[bits[0]]
    combined = source | {
        "parallel" + k: switched[k] for b in BLOCKS[1:] for k in blocks[b]
    }
    return np.array([combined[k] for k in keys])


def score(rows: list, values: np.ndarray, scales: dict) -> dict:
    """Use exactly the post-initial equal-event target losses of the pilot."""
    truth = np.array([[r.targets[k] for k in TARGETS] for r in rows])
    err = (values[:, :3] - truth)[:, :, 1:]
    nmse = np.mean(err**2, axis=2) / np.square([scales[k] for k in TARGETS])
    if not np.isfinite(nmse).all():
        raise ValueError("Nonfinite loss")
    return {
        "per_target": dict(zip(TARGETS, nmse.mean(axis=0).tolist(), strict=True)),
        "minimum": dict(
            zip(TARGETS, values[:, :3].min(axis=(0, 2)).tolist(), strict=True)
        ),
        "minimum_U_minus_Uii": float(
            np.min(values[:, 2] - np.array([r.auxiliaries["Uii"] for r in rows]))
        ),
        "events": {
            r.trajectory_id: {
                "nmse": dict(zip(TARGETS, nmse[i].tolist(), strict=True)),
                "final": dict(
                    zip((*TARGETS, "memory"), values[i, :, -1].tolist(), strict=True)
                ),
            }
            for i, r in enumerate(rows)
        },
    }


def terminal_parts(
    engine: tf._Rollout, records: list, x: np.ndarray, observed: list, y: np.ndarray
) -> dict:
    """Isolate each additive term with the source model left intact.

    Gp's contribution includes its complete relaxation dynamics. U uses
    the actual Gp, so its direct glucose and memory terms do not overlap.
    """

    def suppress(*gains: str) -> np.ndarray:
        w = x.copy()
        for k in gains:
            w[engine.parameters.index("parallel" + k)] = 0.0
        return np.stack([v for v, _ in engine.run(records, w)])

    no_memory = suppress("auto0b3")
    no_direct = suppress("auto2b0")
    no_glucose = suppress("auto2b2")
    neither = suppress("auto2b0", "auto2b2")
    np.testing.assert_allclose(no_memory[:, 3], y[:, 3], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        no_direct[:, 2] + no_glucose[:, 2], y[:, 2] + neither[:, 2], atol=1e-10, rtol=0
    )
    parts = {
        "Gp_from_memory": y[:, 0] - no_memory[:, 0],
        "Gp_rest": no_memory[:, 0],
        "U_from_memory": y[:, 2] - no_direct[:, 2],
        "U_from_Gp": y[:, 2] - no_glucose[:, 2],
        "U_rest": neither[:, 2],
    }
    return {
        row.trajectory_id: {
            "time": row.time[-1],
            "observed": {k: row.targets[k][-1] for k in TARGETS},
            **{k: float(v[i, -1]) for k, v in parts.items()},
        }
        for i, row in enumerate(observed)
    }


def run_swaps(sample: tuple, label: str) -> dict:
    """Run all 16 combinations in both systems on coarse and fine grids."""
    old, rows, source, params, scales, steps = sample
    chosen = source["models"]["meal3"]["modes"]["joint"]["branches"][label]
    endpoints = (params, chosen["parameters"])
    if set(params) != set(endpoints[1]) or not chosen["passed"]:
        raise ValueError("Unqualified endpoint")
    g, f, blocks = parallel(old)
    names = [COPY["Gp"], "I", COPY["U"], COPY["autoM0"], "Gp", "U", "autoM0"]
    engines = [tf._Rollout(g, f, names, h) for h in tf.replay_grid(steps)]
    compiled = [(m, [m.record(r) for r in rows]) for m in engines]
    saved = {}
    caption = "Cascade A" if label == "retained" else "Cascade B"
    for k, key in enumerate(("D-33", caption)):
        events = source["display"][key]
        if [r.trajectory_id for r in rows] != [r["trajectory_id"] for r in events]:
            raise ValueError("Panel order changed")
        saved[k] = np.array([[r["predicted"][t] for t in TARGETS] for r in events])
    report = {}
    parts = {}
    scale = np.array([scales[k] for k in TARGETS])[None, :, None]
    for coupled in (False, True):
        by_code = {}
        for bits in product("01", repeat=4):
            code = "".join(bits)
            forecasts = []
            for m, records in compiled:
                x = vector(m.parameters, blocks, endpoints, code, coupled)
                forecasts.append(np.stack([y for y, _ in m.run(records, x)]))
            low, y = forecasts
            grid = float(np.max(abs(low[:, :3] - y[:, :3]) / scale))
            if grid > 0.01:
                raise ValueError("Unresolved replay grid")
            if coupled or len(set(code)) == 1:
                np.testing.assert_allclose(y[:, [0, 2, 3]], y[:, 4:], atol=1e-8, rtol=0)
            # In fixed-insulin mode, the generating subsystem must stay
            # identical to the archived original or revised endpoint.
            if not coupled or len(set(code)) == 1:
                np.testing.assert_allclose(
                    y[:, [4, 1, 5]], saved[int(code[0])], atol=1e-8, rtol=0
                )
            if coupled and len(set(code)) == 1:
                parts[code] = terminal_parts(m, records, x, rows, y)
            by_code[code] = score(rows, y[:, :4], scales) | {"max_grid_delta_sd": grid}
        report["coupled" if coupled else "fixed_generated_insulin"] = by_code
    return {
        "blocks": blocks,
        "swaps": report,
        "final_contributions": parts,
        "memory_minutes": {
            code: float(np.sqrt(300) * np.exp(-endpoints[i]["autoM0r"]))
            for i, code in enumerate(("0000", "1111"))
        },
    }


def intake() -> tuple:
    """Bind the upstream forecasts and require unchanged downstream equations."""
    source = pilot.sealed_read(pilot.ROOT / "summary.json")
    if source["artifact_sha256"] != SOURCE:
        raise ValueError("Different cascade reference")
    case, _ = pilot.intake()
    (_, item, raw), prior = pilot.dp.edit(case, "meal3")
    spec = item["spec"]
    old = case[0][1]["spec"]
    for name in COPY:
        if old["formula"]["equations"][name] != spec["formula"]["equations"][name]:
            raise ValueError("Changed downstream equations")
    if any(
        spec["graph"]["initializers"][k] != v
        for k, v in old["graph"]["initializers"].items()
    ):
        raise ValueError("Changed starting state")
    fit = prior["fit"]
    return (
        spec,
        tf._rows(raw, "train"),
        source,
        fit["parameters"],
        fit["scales"],
        fit["rk4_substeps"],
    )


def run(root: Path) -> dict:
    """Cache one paired swap study per independently fitted start."""
    sample = intake()
    with pilot._lock(root):
        plan = pilot.sealed_write(
            root / "plan.json",
            {
                "upstream": SOURCE,
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "spec": pilot.content_hash(sample[0]),
                "panel": pilot.content_hash(
                    [r.model_dump(mode="json") for r in sample[1]]
                ),
                "block_order": list(BLOCKS),
                "bit_one": "revised",
                "bit_zero": "D-33",
                "scope": "Diagnostic hybrids only. Inspect domain minima.",
            },
        )
        results = {
            s: pilot.checkpoint(
                root / "swaps",
                s,
                pilot.content_hash([plan, s]),
                partial(run_swaps, sample, s),
            )
            for s in pilot.STARTS
        }
        return pilot.sealed_write(
            root / "summary.json", {"plan": plan["artifact_sha256"], "starts": results}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    result = run(cli.parse_args().root)
    for key, r in sorted(result["starts"].items()):
        for mode, table in sorted(r["swaps"].items()):
            for code, d in sorted(table.items()):
                print(
                    key,
                    mode,
                    code,
                    *[round(d["per_target"][k], 6) for k in TARGETS],
                    round(d["minimum_U_minus_Uii"], 6),
                )
    print(result["artifact_sha256"])
