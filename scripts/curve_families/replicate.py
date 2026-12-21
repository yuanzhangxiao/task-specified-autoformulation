"""Reuse the same proposals on independent synthetic training schedules."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import arity, blind, fit, information, parents, positive, run

SEEDS = tuple(range(6100, 6124, 2))
EPS = 1e-10


def training(name: str, seed: int) -> dict:
    """Refit the same three affine gains from scratch on the supplied draw."""
    rows, matrix = positive.simulate(name, seed, 10)
    case = positive.make("linear")["case"]
    case["rows"] = rows
    theta = np.linalg.lstsq(
        matrix, np.concatenate([r["targets"]["y"] for r in rows]), rcond=None
    )[0]
    case["spec"]["formula"]["parameters"] = dict(
        zip("abc", theta.tolist(), strict=True)
    )
    slots, patterns, meta = parents.samples(case)
    return {"case": case, "slots": slots, "patterns": patterns, **meta}


def policies(forms: list[str] | None) -> dict:
    """No usable reply keeps the original parent in every generated arm."""
    if forms is None:
        return {
            "small": ("small", []),
            "three_shapes": ("three_shapes", []),
            "wide": ("wide", []),
            "known": ("proposed", list(positive.SUPPLIED)),
        }
    return {
        "arity": ("proposed", arity.substitutes(forms)),
        "proposed": ("proposed", forms),
        "combined": ("combined", forms),
    }


def _fit(job) -> tuple[str, str]:
    path, pin, name, seed, forms = job
    tag = f"{name}-{seed}"
    folder = path / tag
    box = training(name, seed)
    key = content_hash([pin, tag, box])
    with _lock(folder):
        parent = locks.stage(
            folder, "reference", key, partial(fit.reference, box["case"])
        )
        model = {
            "parent": box["case"]["spec"],
            "scale": parent["report"]["fit"]["scales"]["y"],
        }
        choices = {}
        for arm, (policy, shapes) in policies(forms).items():
            item = folder / arm
            item.mkdir(exist_ok=True)
            idea = {"forms": shapes}
            lock = content_hash([key, arm, policy, idea, parent])
            task = partial(run.matched, item, lock, box, parent, policy, idea)
            result = locks.stage(item, "result", lock, task)
            choices[arm] = {
                "model": result["selected"],
                "training": result["scores"]["nmse"],
                "solves": result["solves"],
                "edits": result["edits"],
                "digest": sealed_read(item / "result.json")["artifact_sha256"],
            }
        if forms is None:
            rank = sealed_read(folder / "wide" / "rank-0.json")
            model["summary_test"] = locks.stage(
                folder,
                "diagnostic",
                content_hash([key, rank["artifact_sha256"]]),
                partial(information.diagnose, box, rank["value"]["chosen"]),
            )
        receipt = sealed_write(
            folder / "choices.json",
            {
                "plan": pin,
                "name": name,
                "seed": seed,
                "training": content_hash(box),
                "arms": choices,
                **model,
            },
        )
        print(tag, sum(v["solves"] for v in choices.values()), flush=True)
        return tag, receipt["artifact_sha256"]


def _identity() -> dict:
    return {
        "fit": information._identity(),
        "modules": {
            Path(x.__file__).stem: content_hash(Path(x.__file__).read_text())
            for x in [arity, blind]
        },
        "code": content_hash(Path(__file__).read_text()),
    }


def _ideas(source: Path) -> dict:
    """Use the original anonymous blind controls without querying any provider."""
    index = blind.stage(source)
    received = run.suggestions(source, index)
    return {k: received[x["label"]] for k, x in index["tasks"].items()}


def _settings(source: Path, generated: bool) -> dict:
    ideas = _ideas(source) if generated else {}
    return {
        "ideas": ideas,
        "seeds": list(SEEDS),
        "cases": list(positive.TRUTHS),
        "protocol": content_hash(
            (Path(__file__).parents[2] / "docs/PHASE_C_FAMILY_REPLICATION.md")
            .read_text()
            .split("<!-- results -->")[0]
            .rstrip()
        ),
    }


def _ids():
    return [(name, seed) for name in positive.TRUTHS for seed in SEEDS]


def freeze(root: Path, source: Path, generated: bool, workers: int = 1) -> dict:
    """No fresh schedules exist on this code path."""
    path = root / ("generated" if generated else "controls")
    config, code = _settings(source, generated), _identity()
    with _lock(path):
        pin = locks.pin(path, config, code)
        jobs = [
            (
                path,
                pin,
                name,
                seed,
                config["ideas"][name]["forms"] if generated else None,
            )
            for name, seed in _ids()
        ]
        with ProcessPoolExecutor(max_workers=workers) as group:
            records = dict(group.map(_fit, jobs))
        if code != _identity() or config != _settings(source, generated):
            raise ValueError("Changed experiment while fitting")
        return sealed_write(path / "freeze.json", {"plan": pin, "records": records})


def _read(root: Path, source: Path, generated: bool) -> tuple[str, dict]:
    path = root / ("generated" if generated else "controls")
    plan = sealed_read(path / "plan.json")
    records = sealed_read(path / "freeze.json")
    config = _settings(source, generated)
    if (
        not plan["training_only"]
        or plan["code"] != _identity()
        or plan["config"] != config
        or records["plan"] != plan["artifact_sha256"]
        or set(records["records"]) != {f"{n}-{s}" for n, s in _ids()}
    ):
        raise ValueError("Unrecognized or incomplete freeze")
    out = {}
    for name, seed in _ids():
        tag = f"{name}-{seed}"
        chosen = sealed_read(path / tag / "choices.json")
        if (
            records["records"][tag] != chosen["artifact_sha256"]
            or chosen["name"] != name
            or chosen["seed"] != seed
            or chosen["plan"] != records["plan"]
            or sorted(chosen["arms"]) != sorted(policies([] if generated else None))
        ):
            raise ValueError("Unexpected model receipt")
        out[tag] = chosen
    return records["artifact_sha256"], out


def _score(row: dict, extra: dict) -> dict:
    if any(row[k] != extra[k] for k in ("name", "seed", "training", "parent", "scale")):
        raise ValueError("Different training data or starting equations")
    fresh, _ = positive.simulate(row["name"], row["seed"] + 1, 6)
    results = {}
    for key, fit_result in (row["arms"] | extra["arms"]).items():
        score = positive.score(fit_result["model"], fresh, row["scale"])
        if not isfinite(score) or score < 0:
            raise ValueError("Nonfinite forecast")
        results[key] = {
            "fresh": score,
            "training": fit_result["training"],
            "solves": fit_result["solves"],
            "edits": len(fit_result["edits"]),
        }
    return {
        "name": row["name"],
        "seed": row["seed"],
        "summary_test": row["summary_test"],
        "schedule": content_hash(fresh),
        "results": results,
    }


def summarize(rows: list[dict]) -> dict:
    """Aggregate only within each known mechanism, with one vote per training draw."""
    if (
        not rows
        or len({r["name"] for r in rows}) != 1
        or len({r["seed"] for r in rows}) != len(rows)
    ):
        raise ValueError("Expected distinct draws for one system")
    scores = {k: [row["results"][k] for row in rows] for k in rows[0]["results"]}

    def contrast(arm, other):
        delta = [
            x["fresh"] - y["fresh"]
            for x, y in zip(scores[arm], scores[other], strict=True)
        ]
        return {
            "lower": sum(x < -EPS for x in delta),
            "tied": sum(abs(x) <= EPS for x in delta),
            "higher": sum(x > EPS for x in delta),
            "mean_difference": fmean(delta),
        }

    probes = [r["summary_test"]["estimates"] for r in rows if r["summary_test"]["fit"]]
    return {
        "arms": {
            k: {
                "fresh": fmean(v["fresh"] for v in vs),
                "training": fmean(v["training"] for v in vs),
                "solves": sum(x["solves"] for x in vs),
            }
            for k, vs in scores.items()
        },
        "proposed": {
            other: contrast("proposed", other)
            for other in ("small", "three_shapes", "arity")
        },
        "combined": contrast("combined", "wide"),
        "no_gain": len(rows) - len(probes),
        "information": {
            k: {
                "top": sum(s[k]["fraction"] >= 1 - EPS for s in probes),
                "mean": fmean(s[k]["fraction"] for s in probes),
            }
            for k in (probes[0] if probes else {})
        },
    }


def score(root: Path, source: Path) -> dict:
    a, original = _read(root, source, False)
    b, proposals = _read(root, source, True)
    out = root / "scores"
    with _lock(out):
        pin = locks.pin(out, {"fixed": a, "generated": b}, _identity())
        rows = {
            k: locks.stage(
                out, k, content_hash([pin, k]), partial(_score, r, proposals[k])
            )
            for k, r in original.items()
        }
        grouped = {
            name: summarize([v for v in rows.values() if v["name"] == name])
            for name in positive.TRUTHS
        }
        return sealed_write(
            out / "summary.json", {"plan": pin, "draws": rows, "cases": grouped}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["controls", "generated", "score"])
    cli.add_argument(
        "--source", type=Path, required=True, help="Original blind exercise"
    )
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = (
        score(args.root, args.source)
        if args.action == "score"
        else freeze(args.root, args.source, args.action == "generated", args.workers)
    )
    print(result["artifact_sha256"])
