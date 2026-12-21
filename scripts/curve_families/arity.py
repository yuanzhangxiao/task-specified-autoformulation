"""Control for the number of arguments and test for rescaled library terms.

These diagnostics cannot affect the original search. Probe points are
independent of every observation, optimizer and response.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import exchange, grammar, prepare, review, run, search


def substitutes(forms: list[str]) -> list[str]:
    """Replace each slot with a fixed family of the same declared arity."""
    if len(forms) > len(grammar.SLOTS):
        raise ValueError("Too many shape slots")
    used = {True: 0, False: 0}
    result = []
    for form in forms:
        node = grammar.compile_shape(form)
        two = any(isinstance(v, ast.Name) and v.id == "Y" for v in ast.walk(node))
        shape = search.CURVES[used[two]]
        result.append("Y*" + shape if two else shape)
        used[two] += 1
    return result


def _probes(coords: list[str], bindings: list[dict]) -> np.ndarray:
    """Evaluate centered rates on common independent bounded coordinates."""
    import casadi as ca

    # Never interpret raw proposal or channel text as executable code.
    ids = {name: f"s{i}" for i, name in enumerate(coords)}
    parser = RestrictedParser()
    z = ca.SX.sym("z", len(ids))
    symbols = dict(zip(ids.values(), ca.vertsplit(z), strict=True))
    formulas = []
    for item in bindings:
        node = grammar.compile_shape(item["family"])
        arguments = [ids[k] for k in item["arguments"]]
        bound = grammar.bind(node, item["scale"], *arguments)
        formulas.append(_translate(ca, parser.parse(bound, location="probe"), symbols))
    compute = ca.Function("probe", [z], [ca.cse(ca.vertcat(*formulas))])
    samples = np.random.default_rng(20261221).uniform(-1, 1, (len(ids), 192))
    values = np.asarray(compute.map(samples.shape[1])(samples))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite probe")
    return values


def compare(slots: dict, forms: list[str], retained: list[dict]) -> dict:
    """Check individual additions against multiples of each wide expression.

    Coincidence on a finite set of inputs is not proof of equivalence. Two
    different functions can also be indistinguishable along the actual path.
    """
    wide = search.menu(slots, search.families("wide", 0))
    union = search.menu(slots, search.families("combined", 0, tuple(forms)))
    if not wide or not wide.keys() <= union.keys():
        raise ValueError("Missing reference bindings")
    additions = {k: v for k, v in union.items() if k not in wide}
    alternatives = _probes(sorted(slots), [*wide.values(), *additions.values()])
    tested = {}
    reference = alternatives[: len(wide)]
    norms = np.linalg.norm(reference, axis=1)
    if any(norms <= 1e-13):
        raise ValueError("Vanishing reference on probe points")
    unit = reference / norms[:, None]
    refs = list(wide.values())
    for expr, y in zip(additions, alternatives[len(wide) :], strict=True):
        width = float(np.linalg.norm(y))
        if width <= 1e-13:
            tested[expr] = {"class": "near zero"}
            continue
        j = int(np.argmax(np.abs(unit @ y)))
        ratio = float(unit[j] @ y / norms[j])
        delta = float(np.linalg.norm(y - ratio * reference[j]) / width)
        info = {"relative_residual": delta}
        if delta <= 1e-10:
            info.update({"class": "proportional", "wide": refs[j], "ratio": ratio})
        else:
            info.update({"class": "distinct"})
        tested[expr] = info
    terms = []
    for edit in retained:
        expr = edit["expression"]
        if expr not in union:
            raise ValueError("Unmatched addition")
        terms.append(tested.get(expr, {"class": "in wide"}))
    return {
        "additional": len(tested),
        "counts": {
            label: sum(r["class"] == label for r in tested.values())
            for label in ("near zero", "proportional", "distinct")
        },
        "terms": terms,
    }


def _one(job):
    source, output, row, original, plan, idea, pin = job
    tag = row["label"]
    box = prepare.snapshot(source, row)
    stored = source / "generated" / tag
    reference = sealed_read(stored / "reference.json")
    parent = reference["value"]
    if reference["plan"] != content_hash([plan, tag, row]):
        raise ValueError("Mismatched parent")
    local = {"forms": substitutes(idea["forms"])}
    folder = output / tag
    key = content_hash([pin, tag, local, reference["artifact_sha256"]])
    with _lock(folder):
        work = partial(run.matched, folder, key, box, parent, "proposed", local)
        value = locks.stage(folder, "result", key, work)
        stats = review._arm(box["case"], value)
        result = {
            "forms": local["forms"],
            "panel": review.panel(box["case"]["rows"]),
            "metrics": {
                k: stats[k]
                for k in (
                    "nmse",
                    "nmse16",
                    "solves",
                    "screened",
                    "calls",
                    "unknown_calls",
                    "masked_replays",
                    "max_scaled_change",
                )
            },
            "retained": stats["terms"],
        }
        for arm in search.GENERATED:
            record = sealed_read(stored / arm / "result.json")
            if record["artifact_sha256"] != original["arms"][arm]["digest"] or record[
                "plan"
            ] != content_hash([plan, tag, arm, idea, parent]):
                raise ValueError("Mismatched original proposal")
            result[arm] = compare(box["slots"], idea["forms"], record["value"]["edits"])
        print(tag, stats["nmse"], stats["solves"], flush=True)
        return tag, result


def _identity() -> dict:
    return {
        "exchange": exchange._identity(),
        "exchange_driver": content_hash(Path(exchange.__file__).read_text()),
        "driver": content_hash(Path(__file__).read_text()),
    }


def study(source: Path, root: Path, workers: int = 1) -> dict:
    """Fit one fixed arity control for every matched scalar experiment."""
    index, runs, ideas = exchange._verified(source)
    code = _identity()
    with _lock(root):
        pin = locks.pin(root, {"source": runs["artifact_sha256"]}, code)
        jobs = [
            (source, root, row, runs["cases"][tag], runs["plan"], ideas[tag], pin)
            for row in index["tasks"].values()
            if (tag := row.get("label"))
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = dict(pool.map(_one, jobs))
        if code != _identity() or (index, runs, ideas) != exchange._verified(source):
            raise ValueError("Study inputs changed during fitting")
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": records})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    print(study(**vars(cli.parse_args()))["artifact_sha256"])
