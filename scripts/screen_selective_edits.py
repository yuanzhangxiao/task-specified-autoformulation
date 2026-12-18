"""Screen one neutral edit at a time under inherited training protections."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import conditional_edits, neutral_edits
from autoformalism.staged_topology import content_hash
from scripts import confirm_selective_metrics as extra
from scripts.run_public_cstr_discovery import checkpoint

refit = extra.refit


def code() -> str:
    """Bind the screen to the optimizer, expression grammar and replay code."""
    return content_hash(
        [
            Path(__file__).read_text(),
            Path(extra.__file__).read_text(),
            extra.study.implementation(),
        ]
    )


def packet_at(root: Path, label: str, digest: str) -> dict:
    if Path(label).is_absolute() or ".." in Path(label).parts:
        raise ValueError("Invalid parent label")
    data = sealed_read(root / label / "packet.json")["result"]
    if content_hash(data) != digest:
        raise ValueError("Unverified training packet")
    return data


def embed(packet: dict, edit: dict) -> dict:
    """Lift old guard reference vectors at zero without changing their losses."""
    gain = edit["gain"]
    child = packet | {
        "spec": edit["spec"],
        "fit": packet["fit"] | {"parameters": edit["parameters"]},
    }
    engine = refit.solver.refit_feedback.engine_for(child)
    replay = engine.replay({"parameters": edit["parameters"]})
    if (
        not replay
        or replay[1]["curves"] != packet["curves"]
        or replay[0]["parameters"] != packet["fit"]["parameters"] | {gain: 0.0}
        or engine.keys[-1] != gain
        or not engine.free[-1]
    ):
        raise ValueError("Edit does not reproduce the training parent")
    child["fit"] = replay[0]
    for key in ("restricted", "original", "report"):
        report = packet[key]
        child[key] = report | {
            "fit": report["fit"]
            | {"parameters": report["fit"]["parameters"] | {gain: 0.0}}
        }
    return child


def extend(data: dict, edit: dict) -> dict:
    choice = data["choice"]
    chosen = choice["chosen"]
    return data | {
        "packet": embed(data["packet"], edit),
        "choice": choice
        | {"chosen": chosen | {"keys": [*chosen["keys"], edit["gain"]]}},
    }


def _gain_check(search, errors: np.ndarray) -> list[float]:
    """Probe both sides of the new column. Parent directions were already checked."""
    tangent = errors[..., -1]
    unit = max(1.0, float(np.sqrt(np.mean(tangent**2))))
    gaps = []
    for h in (1e-7 / unit, 1e-8 / unit):
        x = np.zeros(len(search.names))
        if min(-search.lo[-1], search.hi[-1]) < h:
            raise ValueError("No interior gain probe")
        gap = 0.0
        for sign in (-1, 1):
            x[-1] = sign * h
            probe = search.evaluate(x)[0][..., 0]
            diff = (probe - errors[..., 0]) / x[-1]
            error = float(np.max(np.abs(tangent - diff) / (1 + abs(tangent))))
            if not np.isfinite(error):
                raise ArithmeticError("Nonfinite probe")
            gap = max(gap, error)
        gaps.append(gap)
    return gaps


def score(data: dict, edit: dict) -> dict:
    """Condition the new gain on all previously selected parent coordinates."""
    request = extend(data, edit)
    choice = request["choice"]
    keys = choice["chosen"]["keys"]
    search = extra.Protected(
        request["packet"], data["original"], data["evidence"], keys, choice["focus"], 5
    )
    errors, _, matrix = search.evaluate(np.zeros(len(keys)), True)
    if (
        np.max(abs(errors[..., 0] - search.reference[..., 0])) > 1e-10
        or not np.isfinite(matrix).all()
        or not np.isclose(matrix[0, 0], choice["loss"], rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("Different locked training loss")
    gap = _gain_check(search, errors)
    audit = {"gap": gap, "calls": search.calls, "jacobians": search.jacobians}
    if max(gap) > 1e-4:
        return audit | {"status": "unresolved", "reason": "Unreliable gain sensitivity"}
    es = refit.sensitivity
    _, _, metrics = es.levels(
        errors,
        search.e.names,
        search.now.events,
        focus=choice["focus"],
        selected=choice["events"],
    )
    for key, j, a, b, _, phases in search.now.regions:
        diff = errors[j, a] - errors[j, b]
        metrics.append(es.Objective(key + "/waveform", diff))
        metrics.extend(es.Objective(key + "/" + k, diff[v]) for k, v in phases.items())
    # Sealed JSON sorts mapping keys. Restore the frozen phase ordering by ID.
    by_name = {m.name: m for m in metrics}
    if (
        len(by_name) != len(metrics)
        or len(metrics) != len(choice["metrics"])
        or any(
            r["name"] not in by_name
            or r["target"] != by_name[r["name"]].target
            or not np.isclose(
                r["loss"], by_name[r["name"]].gram()[0, 0], rtol=1e-10, atol=1e-14
            )
            for r in choice["metrics"]
        )
    ):
        raise ValueError("Different measurement graph")
    return audit | conditional_edits.incremental(
        [by_name[r["name"]] for r in choice["metrics"]],
        search.lo,
        search.hi,
        slacks=matrix[1:],
    )


def _job(folder, source, label, digest, index, expected, pin):
    def compute():
        data = packet_at(source, label, digest)
        edit = neutral_edits.menu(data["packet"], data["choice"]["focus"])[index]
        if content_hash(edit) != expected:
            raise ValueError("Frozen proposal differs")
        row = {k: v for k, v in edit.items() if k not in ("spec", "parameters")}
        try:
            return row | score(data, edit)
        except (
            ValueError,
            ArithmeticError,
            RuntimeError,
            TimeoutError,
            np.linalg.LinAlgError,
        ) as err:
            return row | {"status": "unresolved", "reason": str(err)[:250]}

    row = checkpoint(
        folder,
        f"probe-{index:03d}",
        content_hash([pin, label, index, expected]),
        compute,
    )
    return {k: v for k, v in row.items() if k not in ("edges", "parent", "child")} | {
        "digest": content_hash(row)
    }


def run(source: Path, out: Path, workers: int) -> dict:
    receipt = sealed_read(source / "parents.json")
    if (
        receipt["training_only"] is not True
        or receipt["changes_decisions"] is not False
    ):
        raise ValueError("Training diagnostics only")
    plan = {
        "training_only": True,
        "changes_decisions": False,
        "parents": receipt["artifact_sha256"],
        "protocol": "conditional-edit-screen-1",
        "code": code(),
        "menus": {},
    }
    with _lock(out), ProcessPoolExecutor(max_workers=workers) as pool:
        for label, digest in receipt["records"].items():
            data = packet_at(source, label, digest)
            menu = neutral_edits.menu(data["packet"], data["choice"]["focus"])
            plan["menus"][label] = [content_hash(e) for e in menu]
        pin = sealed_write(out / "plan.json", plan)["artifact_sha256"]
        tasks = {
            label: [
                pool.submit(
                    _job,
                    out / label,
                    source,
                    label,
                    receipt["records"][label],
                    i,
                    h,
                    pin,
                )
                for i, h in enumerate(hashes)
            ]
            for label, hashes in plan["menus"].items()
        }
        results = {}
        for label, futures in tasks.items():
            rows = [f.result() for f in futures]
            pick = conditional_edits.choose(rows)
            print(label, pick, flush=True)
            results[label] = {"choice": pick, "probes": rows}
        return sealed_write(out / "summary.json", plan | {"results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.source, args.out, args.workers)
