"""A paired post-study control. Permit measured channels to act in both directions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.formal_task import Task
from scripts.feedback_paths import graph
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import fit_panel, fixed, probes, requirements, sources, training, transfer

ORIGINAL = "426f60e29dc50d349fb508b78e76b9fd0967505a6a13be12fe5314c2080f6f5b"
PROTOCOL = ids.PROJECT / "docs/PHASE_C_MEASURED_ROLE_CONTROL.md"


def pairs(b: Brief) -> tuple[tuple[str, str], ...]:
    """Consider all endpoint and additional target pairs equally."""
    core = probes.Endpoints(b.text, b.task).y
    return tuple((a, b0) for a in core for b0 in b.y if b0 not in core)


def augment(b: Brief, original: graph.Model) -> graph.Model:
    """Only add missing links. On overflow, keep the original unchanged."""
    original.validate(b)
    needed = {edge for u, v in pairs(b) for edge in ((u, v), (v, u))} - original.edges
    if not needed or len(original.flows) + len(needed) > graph.MAX_FLOWS:
        return original
    more = tuple(
        graph.Flow(("+" + t,), "level", (s,), free=True) for s, t in sorted(needed)
    )
    candidate = replace(original, flows=original.flows + more)
    candidate.validate(b)
    return candidate


def change(b: Brief, o: dict) -> dict:
    if "unsupported" in o:
        return o
    model = graph.restore(b, o["model"])
    if model.key != o["structure"]:
        raise ValueError("Wrong matched structure")
    updated = augment(b, model)
    return (
        o
        if updated is model
        else o | {"model": asdict(updated), "structure": updated.key}
    )


def run(args):
    src, dst, old, previous, tag, plan = args
    t = training.receive(src)
    options = locks.plain(probes.roster(t))
    matched = fit_panel.restore(src, old, previous, tag)
    if not pairs(t.brief) or options != {k: v["option"] for k, v in matched.items()}:
        raise ValueError("Changed enrollment or original search")
    with _lock(dst):
        roster = locks.plain({k: change(t.brief, o) for k, o in options.items()})
        files = {p.name: ids.sha(p) for p in src.iterdir()}
        stamp = ids.content_hash({"packet": files, "method": plan})
        book = ids.write(dst / "roster.json", {"inputs": stamp, "roster": roster})
        results = {}
        for k, item in sorted(roster.items()):
            ticket = ids.content_hash([book[ids.DIGEST], k])
            trial = locks.stage(
                dst,
                k,
                ticket,
                lambda i=item, n=k: probes.trial(t, i)
                if i != options[n]
                else matched[n]["result"],
            )
            results[k] = ids.content_hash(trial)
        record = ids.write(
            dst / "receipts.json", {"roster": book[ids.DIGEST], "fits": results}
        )
    return src.name, record[ids.DIGEST]


def enroll(root: Path) -> list[str]:
    """Read the declared roles alone. This is independent of the scientific reader."""
    roster = fit_panel.design(root)
    targets = []
    for key, meta in sorted(roster.items()):
        task = root / "packets" / key / "task.json"
        if ids.sha(task) != meta["files"]["task.json"]:
            raise ValueError("Unrecognized contract")
        if pairs(Brief("", Task.model_validate(read_seal(task)))):
            targets.append(key)
    if not targets:
        raise ValueError("No additional measured target")
    return targets


def method() -> dict:
    return {
        "protocol": ids.sha(PROTOCOL),
        "previous": ORIGINAL,
        "fits": sources.FITS,
        "source": ids.sha(Path(__file__)),
        "engine": fit_panel.code(),
        "assessment": transfer.plan(sources.FITS, fit_panel.DESIGN),
    }


def build(root: Path, workers: int) -> str:
    """Hold all new findings until the supplementary fits have been fixed."""
    first = ids.read(root / "fits/index.json", sources.FITS)
    ids.read(root / "verification/index.json", ORIGINAL)
    output = root / "linked" / "fits"
    with _lock(output):
        ticket = ids.write(output / "plan.json", method())[ids.DIGEST]
        keys = enroll(root)
        pending = [
            (
                root / "packets" / k,
                output / k,
                root / "fits" / k,
                first["results"][k],
                first["plan"],
                ticket,
            )
            for k in keys
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            index = dict(pool.map(run, pending))
        return ids.write(output / "index.json", {"plan": ticket, "results": index})[
            ids.DIGEST
        ]


def grade(root: Path, reader: Path, pin: str, workers: int, *, verify=False) -> str:
    sealed = ids.read(root / "linked/fits/index.json", pin)
    if sealed["plan"] != ids.content_hash(method()) or sorted(
        sealed["results"]
    ) != enroll(root):
        raise ValueError("Unexpected supplemental study")
    output = root / "linked" / "verification"
    with _lock(output):
        mapping = requirements.supplied(reader)
        ticket = ids.write(
            output / "plan.json", {"linked": pin, "method": sealed["plan"]}
        )[ids.DIGEST]
        pending = [
            (
                root / "packets" / k,
                output / k,
                root / "linked/fits" / k,
                digest,
                sealed["plan"],
                mapping,
                ticket,
                verify,
            )
            for k, digest in sorted(sealed["results"].items())
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outcome = dict(pool.map(transfer.assess, pending))
        return ids.write(output / "index.json", {"method": ticket, "results": outcome})[
            ids.DIGEST
        ]


def retrieve(root: Path, pin: str) -> tuple[dict, dict]:
    output = root / "linked"
    index = ids.read(output / "verification/index.json", pin)
    plan = ids.read(output / "verification/plan.json", index["method"])
    original = ids.read(output / "fits/index.json", plan["linked"])
    if (
        plan["method"] != original["plan"]
        or original["plan"] != ids.content_hash(method())
        or original["results"].keys() != index["results"].keys()
        or enroll(root) != sorted(original["results"])
    ):
        raise ValueError("Changed matched protocol")
    fits, grades = {}, {}
    for k, d in index["results"].items():
        q = ids.read(output / "verification" / k / "assessment.json", d)
        if q["ticket"] != index["method"] or q["fits"] != original["results"][k]:
            raise ValueError("Unmatched supplementary result")
        fits[k] = fit_panel.restore(
            root / "packets" / k, output / "fits" / k, q["fits"], original["plan"]
        )
        grades[k] = q
    return grades, fits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reader", type=Path, default=Path("output") / fixed.READER)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    fits = build(args.root, args.workers)
    print("Supplementary fits", fits, flush=True)
    print(
        "Supplementary grades",
        grade(args.root, args.reader, fits, args.workers, verify=args.verify),
    )
