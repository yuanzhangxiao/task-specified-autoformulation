"""Compare original and delayed input gains after one locked graph choice."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.forecast_all import score
from scripts.graph_choice import policy, study
from scripts.graph_extrapolation import train
from scripts.graph_findings import replay
from scripts.graph_panel import panel
from scripts.graph_release import locks, release

from . import revision


def plans(source, base, compact, paths):
    """Inspect parent decisions. Filter by graph type and recorded acceptance."""
    cases = {}
    if (base is None) != (compact is None):
        raise ValueError("Pass both separate sources or neither")
    if base is None:
        prior = sealed_read(source / "plan.json")
        with _lock(source):
            key, parts = train.plan(source, paths, prior["config"]["count"])
        locked = train.check(source, parts, key)
        for tag, p, spec in train.cases(paths, parts):
            work = source / tag
            cases[tag] = (
                p,
                spec,
                locked["decisions"][tag],
                work / "selection",
                work / "panel",
                work / "compact",
            )
    else:
        locked = study.verify(source, base, compact, paths)
        assignment = parents.manifest(paths)
        for p in paths:
            for fold, spec in assignment[p.name].items():
                tag = p.name + "/" + fold
                cases[tag] = (
                    p,
                    spec,
                    locked["records"][tag],
                    source / tag,
                    base / tag,
                    compact / tag,
                )
    eligible = {}
    skipped = {}
    for tag, case in sorted(cases.items()):
        _, spec, key, folder, *_ = case
        sel = sealed_read(folder / "choice.json")
        if (
            sel["artifact_sha256"] != key
            or sel["public"] != spec["public"]
            or not sel["training_only"]
        ):
            raise ValueError("Different parent lock")
        if sel["name"] == "compact" and sel["review"]["accept"]:
            eligible[tag] = case
        else:
            skipped[tag] = (
                "other_graph" if sel["name"] != "compact" else "earlier_graph_protected"
            )
    return {
        "input": locked["artifact_sha256"],
        "skipped": skipped,
        "eligible": sorted(eligible),
    }, eligible


def fit_one(root, tag, case, protect):
    path, spec, key, *folders = case
    _, rows = parents.complement(path, spec)
    _, proposal, chosen = policy.restore(*folders)
    if key != chosen["artifact_sha256"]:
        raise ValueError("Different selected graph")
    result = revision.refine(root / tag, proposal, chosen, rows, protect=protect)
    print(tag, len(result["attempts"]), result["choice"], flush=True)
    return tag, result["artifact_sha256"]


def issue(root, tag, case, digest):
    path, spec, *_ = case
    sel = revision.load(root / tag, digest)
    rows = release.packet(path)[1]
    requests = {
        r["trajectory_id"]: inputs(r)
        for r in rows
        if not spec["omit"] or r["trajectory_id"] in spec["omit"]
    }
    if not requests or (spec["omit"] and sorted(requests) != sorted(spec["omit"])):
        raise ValueError("Incomplete assignment")
    events = {k: revision.issue_one(sel, v) for k, v in requests.items()}
    gap = 0.0
    if sel["choice"]:
        check = revision.alternative(
            sel,
            sel["attempts"][sel["choice"]],
            list(requests.values()),
            independent=True,
        )
        for new, reference in zip(events.values(), check, strict=True):
            exact = new["attempts"][new["selected"]]
            if not new["fallback"]:
                gap = max(
                    gap,
                    max(
                        replay.difference(
                            exact["predicted"], reference, sel["contract"]["scales"]
                        ).values()
                    ),
                )
        if gap > 1e-4:
            raise ArithmeticError("Independent integration mismatch")
    saved = sealed_write(
        root / tag / "issued.json",
        {
            "decision": digest,
            "checked": bool(sel["choice"]),
            "error_sd": gap,
            "events": events,
        },
    )
    return tag, saved["artifact_sha256"]


def evaluate(root, case, model, digest):
    path, spec, *_ = case
    saved = sealed_read(root / "issued.json")
    if digest != saved["artifact_sha256"] or saved["decision"] != model:
        raise ValueError("Wrong forecast")
    train_sd = score._scales(parents.complement(path, spec)[1])
    records = {}
    for row in release.packet(path)[1]:
        name = row["trajectory_id"]
        if spec["omit"] and name not in spec["omit"]:
            continue
        prediction = saved["events"][name]
        if prediction["design"] != content_hash(inputs(row)):
            raise ValueError("Different request")
        records[name] = {
            k: score.error(row, prediction["attempts"][arm], train_sd)["nmse"]
            for k, arm in (("before", "parent"), ("after", prediction["selected"]))
        }
    return {
        "integration": saved["error_sd"],
        "omission": bool(spec["omit"]),
        "events": records,
    }


def identity():
    return {
        "study": content_hash(Path(__file__).read_text()),
        "training": revision.identity(),
        "source": content_hash(study.identity()),
        "grouped": content_hash(train.identity()),
        "metrics": content_hash(Path(score.__file__).read_text()),
    }


def run(
    root: Path,
    source: Path,
    paths: list[Path],
    *,
    base=None,
    compact=None,
    workers=1,
    protect=False,
):
    panel.valid(root, paths)
    for folder in (source, base, compact):
        if folder is not None:
            panel.valid(root, [folder])
    config, cases = plans(source, base, compact, paths)
    with _lock(root):
        code = identity()
        key = locks.pin(root, config | {"protected_training": protect}, code)
        jobs = [(root, tag, arg) for tag, arg in cases.items()]
        model = train.execute(fit_one, [(*job, protect) for job in jobs], workers)
        edits = sealed_write(root / "models.json", {"plan": key, "models": model})
        frozen = train.execute(issue, [(*job, model[job[1]]) for job in jobs], workers)
        new = sealed_write(
            root / "issued.json",
            {"trained": edits["artifact_sha256"], "digests": frozen},
        )
        metrics = {
            k: evaluate(root / k, v, model[k], frozen[k]) for k, v in cases.items()
        }
        if code != identity() or plans(source, base, compact, paths)[0] != config:
            raise ValueError("Changing run")
        return sealed_write(
            root / "scores.json",
            {"forecasts": new["artifact_sha256"], "results": metrics},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--compact", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--protect",
        action="store_true",
        help="Constrain each output and matched response in training",
    )
    p.add_argument("paths", nargs="+", type=Path)
    print(run(**vars(p.parse_args()))["artifact_sha256"])
