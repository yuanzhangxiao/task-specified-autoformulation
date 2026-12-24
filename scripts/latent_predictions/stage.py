"""Create public question packets or verify completed journals. No outcome access."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import prepare
from scripts.graph_release import locks, release
from scripts.latent_hybrid import worker

from . import pair_worker, questions, sources

PROTOCOL = ids.PROJECT / "docs/PHASE_C_LATENT_PREDICTIONS_PLAN.md"


def code() -> dict:
    return {
        "protocol": ids.sha(PROTOCOL),
        "module": ids.sha(Path(__file__)),
        "extract": ids.sha(Path(sources.__file__)),
        "messages": ids.sha(Path(questions.__file__)),
        "worker": ids.sha(Path(worker.__file__)),
        "adapter": ids.sha(Path(pair_worker.__file__)),
        "launcher": ids.sha(Path(worker.__file__).with_name("run.sh")),
        "tasks": ids.sha(prepare.CATALOG),
    }


def public(docs: list[Path], cases: dict, model: str):
    catalog = prepare.catalog(prepare.CATALOG)
    texts = {ids.sha(p): p.read_text() for p in docs}
    packets = {}
    for k, case in cases.items():
        doc = case["document"]
        task, citations, _ = catalog[doc]
        prepare._citations(task, texts[doc], citations)
        external = [
            c.name
            for c in task.channels
            if c.role == "external_inputs" and c.use != "excluded"
        ]
        packets[k] = {"text": texts[doc], "role": case["role"], "external": external}
    jobs = questions.plans(cases, packets, model)
    mapping = {
        k: {
            r: worker.digest(questions.packet(**params, rival=r))
            for r in questions.RIVALS
        }
        for k, params in packets.items()
    }
    return jobs, mapping


def build(folder: Path, parent: Path, docs: list[Path], author: str, model: str):
    pins = release.read_json(folder / "inputs.json")
    with _lock(folder):
        plan = ids.write(
            folder / "protocol.json",
            {
                "code": code(),
                "pins": pins,
                "author": author,
                "model": model,
                "documents": {p.parent.name: ids.sha(p) for p in docs},
            },
        )[ids.DIGEST]

        def collect():
            rows, missing = sources.cases(parent, docs, pins, author)
            return {"cases": rows, "skipped": missing}

        roster = locks.stage(folder, "roster", plan, collect)
        jobs, mapping = public(docs, roster["cases"], model)
        batches = {}
        for job, record in sorted(jobs.items()):
            sub = folder / "jobs" / job
            questions.stage(sub, record)
            batches[job] = worker.digest(record)
            print(
                job,
                len(list(pair_worker.batch(worker, record))),
                batches[job],
                flush=True,
            )
        return ids.write(
            folder / "design.json",
            {
                "protocol": plan,
                "roster": worker.digest(roster),
                "jobs": batches,
                "mapping": mapping,
            },
        )[ids.DIGEST]


def read(folder: Path, pin: str) -> tuple:
    head = ids.read(folder / "design.json", pin)
    plan = ids.read(folder / "protocol.json", head["protocol"])
    if code() != plan["code"]:
        raise ValueError("Design implementation changed")
    roster = release.read_json(folder / "roster.json")
    if (
        roster["plan"] != head["protocol"]
        or worker.digest(roster["value"]) != head["roster"]
    ):
        raise ValueError("Different archive")
    ids.check(roster, roster[ids.DIGEST])
    return head, plan, roster["value"]["cases"]


def audit(folder: Path, pin: str):
    head, _, _ = read(folder, pin)
    data = {}
    for job, ref in head["jobs"].items():
        loc = folder / "jobs" / job
        plan = release.read_json(loc / "plan.json")
        if worker.digest(plan) != ref:
            raise ValueError("Different provider packet")
        result = questions.replies(loc, plan)
        if result.keys() & data.keys():
            raise ValueError("Duplicate payment")
        data.update(result)
    if set(data) != {k for r in head["mapping"].values() for k in r.values()}:
        raise ValueError("Incomplete public comparison")
    return ids.write(folder / "answers.json", {"design": pin, "records": data})[
        ids.DIGEST
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("build")
    prep.add_argument("folder", type=Path)
    prep.add_argument("parent", type=Path)
    prep.add_argument("docs", nargs="+", type=Path)
    prep.add_argument("--author", choices=worker.MODELS, default="qwen")
    prep.add_argument("--model", choices=worker.MODELS, default="qwen")
    check = sub.add_parser("audit")
    check.add_argument("folder", type=Path)
    check.add_argument("design")
    a = cli.parse_args()
    if a.action == "build":
        print(build(a.folder, a.parent, a.docs, a.author, a.model))
    else:
        print(audit(a.folder, a.design))
