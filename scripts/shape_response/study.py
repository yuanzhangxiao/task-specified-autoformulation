"""Bind each earlier decision to one repair and lock all input-only forecasts."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.forecast_all import fit, issue, paired_inputs
from scripts.graph_release import locks, release

from . import affine, landmarks, revision


def identity():
    return {
        "study": content_hash(Path(__file__).read_text()),
        "interventions": paired_inputs.identity(),
        "revision": revision.identity(),
    }


def manifest(paths, prior):
    roster = fit.verify(prior / "numerical3", prior / "base", paths)
    pairs = paired_inputs.manifest(paths, roster)
    plan = sealed_read(prior / "paired/plan.json")
    locked = sealed_read(prior / "paired/locked.json")
    selected = {k: c for k, c in pairs["cases"].items() if c["status"] == "ready"}
    if (
        plan["config"] != pairs
        or plan["code"] != paired_inputs.identity()
        or plan["artifact_sha256"] != locked["plan"]
        or selected.keys() != locked["results"].keys()
    ):
        raise ValueError("Different intervention omissions")
    for key, case in selected.items():
        old = sealed_read(prior / "paired" / key / "predictions.json")
        if old["artifact_sha256"] != locked["results"][key] or old["case"] != case:
            raise ValueError("Different earlier decision")
        selected[key] = {**case, "decision": old["omitted"]["recommendation"]}
    return {
        "cases": parents.manifest(paths),
        "decisions": roster["records"],
        "pairs": selected,
        "previous": roster["artifact_sha256"],
        "previous_pairs": locked["artifact_sha256"],
    }


def jobs(paths, prior, study):
    for p in sorted(paths):
        text, rows = release.packet(p)
        for fold, v in sorted(study["cases"][p.name].items()):
            subset = [r for r in rows if r["trajectory_id"] not in v["omit"]]
            if content_hash([text, subset]) != v["public"]:
                raise ValueError("Different fitting subset")
            key = p.name + "/" + fold
            requests = {
                r["trajectory_id"]: inputs(r)
                for r in rows
                if fold == "full" or r["trajectory_id"] in v["omit"]
            }
            yield (
                key,
                prior / "base" / key,
                prior / "numerical3" / key,
                study["decisions"][key],
                v["public"],
                subset,
                requests,
            )
        for exp, v in sorted(study["pairs"].items()):
            if v["packet"] != p.name:
                continue
            folder = prior / "paired" / exp
            subset = [r for r in rows if r["trajectory_id"] in v["retain"]]
            if content_hash([text, subset]) != v["subset"]:
                raise ValueError("Different intervention complement")
            designs = paired_inputs.requests(paired_inputs._designs(rows), v)
            labels = [v["event"], "input_reset", *sorted(v["controls"])]
            if len(set(labels)) != len(labels):
                raise ValueError("Reserved intervention key")
            requests = dict(zip(labels, designs, strict=True))
            yield (
                p.name + "/" + exp,
                folder / "base",
                folder / "numerical",
                v["decision"],
                v["subset"],
                subset,
                requests,
            )


def attempts(export, requests):
    result = {}
    revision.check(export)
    saved = {}
    for arm, key in sorted(export.get("alternatives", {}).items()):
        if not key:
            continue
        if key not in saved:
            calls = {}
            for label, event in sorted(requests.items()):

                def run(e=event, a=arm):
                    return revision.forecast(export, [e], a)[0], {}

                calls[label] = issue._attempt(run, event, export["domains"])
            saved[key] = calls
        result[arm] = saved[key]
    return result


def _one(root, pin, job):
    key, base, num, digest, public, rows, requests = job
    out = root / key
    with _lock(out):
        config = {
            "study": pin,
            "key": key,
            "parent": digest,
            "training": public,
            "requests": content_hash(requests),
        }
        receipt = locks.pin(out, config, identity())
        if not landmarks.support(rows):
            info = {"status": "unchanged", "reason": "no_repeated_one_sided_input"}
        else:
            context = issue.context(num, base, digest)
            if context["fit"]["public"] != public:
                raise ValueError("Unverified training complement")
            parent = affine.parent(context)
            export = revision.fit(out / "fit", parent, rows)
            predictions = locks.stage(
                out, "predictions", receipt, lambda: attempts(export, requests)
            )
            info = {
                "status": export["status"],
                "reason": export.get("reason"),
                "export": export["artifact_sha256"],
                "forecasts": content_hash(predictions),
                "source": content_hash(parent),
            }
        record = sealed_write(out / "record.json", {"plan": receipt, **info})
        return key, record["artifact_sha256"], info["reason"] or info["status"]


def run(root: Path, prior: Path, paths: list[Path], workers: int):
    if (
        workers < 1
        or not paths
        or any(
            p.resolve().is_relative_to(root.resolve())
            or root.resolve().is_relative_to(p.resolve())
            for p in [prior, *paths]
        )
    ):
        raise ValueError("Independent output and positive worker count required")
    with _lock(root):
        config = manifest(paths, prior)
        code = identity()
        pin = locks.pin(root, config, code)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            waiting = [
                pool.submit(_one, root, pin, job) for job in jobs(paths, prior, config)
            ]
            parts = {}
            count = Counter()
            for i, f in enumerate(as_completed(waiting), 1):
                k, d, status = f.result()
                parts[k] = d
                count[status] += 1
                if i % 20 == 0 or status != "no_repeated_one_sided_input":
                    print(i, len(waiting), status, k, flush=True)
        if code != identity() or manifest(paths, prior) != config:
            raise ValueError("Method or source changed")
        print(count, flush=True)
        return sealed_write(root / "locked.json", {"plan": pin, "records": parts})


def verify(root, prior, paths):
    lock = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    code = identity()
    config = manifest(paths, prior)
    if (
        plan["artifact_sha256"] != lock["plan"]
        or plan["code"] != code
        or plan["config"] != config
    ):
        raise ValueError("Changed study or source")
    seen = {}
    for key, _, _, digest, public, rows, requests in jobs(paths, prior, config):
        out = root / key
        decision = sealed_read(out / "record.json")
        child = sealed_read(out / "plan.json")
        if (
            child["artifact_sha256"] != decision["plan"]
            or child["code"] != code
            or child["config"]
            != {
                "study": lock["plan"],
                "key": key,
                "parent": digest,
                "training": public,
                "requests": content_hash(requests),
            }
        ):
            raise ValueError("Decision plan mismatch")
        if "export" in decision:
            export = sealed_read(out / "fit/export.json")
            revision.check(export)
            entries = sealed_read(out / "predictions.json")
            if (
                decision["export"] != export["artifact_sha256"]
                or decision["status"] != export["status"]
                or export["source"]
                != {"rows": content_hash(rows), "model": decision["source"]}
                or entries["plan"] != decision["plan"]
                or content_hash(entries["value"]) != decision["forecasts"]
                or entries["value"].keys()
                != {a for a, k in export.get("alternatives", {}).items() if k}
                or any(r.keys() != requests.keys() for r in entries["value"].values())
            ):
                raise ValueError("Training result or forecast mismatch")
        elif landmarks.support(rows):
            raise ValueError("Unexplained missing decision")
        seen[key] = decision["artifact_sha256"]
    if seen != lock["records"]:
        raise ValueError("Incomplete panel")
    return lock


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("paths", nargs="+", type=Path)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run(args.root, args.prior, args.paths, args.workers)
    print(verify(args.root, args.prior, args.paths)["artifact_sha256"])
