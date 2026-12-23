"""Join public documents to reviewed meanings before constructing any model."""

from __future__ import annotations

import argparse
import re
from hashlib import sha256
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import formal_contract, formal_task, prose_reader
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import contract as projection
from scripts.cross_response import order_control
from scripts.forecast_all import reference
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold
from scripts.phase_c_run import evidence

CATALOG = Path("configs/phase_c_formal_tasks_v1.json")
FIELDS = {"channels", "initialization", "mechanisms"}
CITES = {"inventory", "signals", "initialization", "requirements"}


def catalog(path: Path) -> dict:
    """Bind a meaning to a public document, never to a variant or training result."""
    data = release.read_json(path)
    if (
        set(data) != {"version", "policy", "readings"}
        or data["version"] != 1
        or set(data["policy"]) != formal_task.Task.model_fields.keys() - FIELDS
        or not data["readings"]
    ):
        raise ValueError("Invalid formal task catalog")
    output = {}
    for item in data["readings"]:
        if (
            set(item) != FIELDS | {"citations", "sources", "review"}
            or not isinstance(item["review"], str)
            or not item["review"].strip()
            or not isinstance(item["sources"], list)
            or not item["sources"]
            or set(item["citations"]) != CITES
        ):
            raise ValueError("Incomplete formal task review")
        task = formal_task.Task.model_validate(
            data["policy"] | {k: item[k] for k in FIELDS}
        )
        for digest in item["sources"]:
            if digest in output:
                raise ValueError("Duplicate source in formal task catalog")
            task.encode(digest)
            output[digest] = (task, item["citations"], item["review"])
    return output


def _citations(task: formal_task.Task, text: str, citations: dict) -> None:
    """Validate line references and symbol coverage. Meaning needs human review."""
    lines = text.splitlines()
    for refs in citations.values():
        if (
            not isinstance(refs, list)
            or not refs
            or any(
                type(i) is not int
                or i < 1
                or i > len(lines)
                or not lines[i - 1].strip()
                for i in refs
            )
        ):
            raise ValueError("Invalid public line reference")
    inventory = "\n".join(lines[i - 1] for i in citations["inventory"])
    for c in task.channels:
        if not re.search(rf"\b{re.escape(c.name)}\b", inventory):
            raise ValueError(f"Missing public declaration of {c.name}")


def _check(task: formal_task.Task, encoded: str, rows: list[dict]) -> dict:
    """Require one construction interface and one consistent public graph audit."""
    if formal_task.decode(encoded, rows) != task:
        raise ValueError("Changed task semantics")
    direct = prose_reader.incumbent(encoded, rows)
    free = projection.screen(encoded, rows)["contract"]
    if (free is not None) != task.unassigned or (direct is not None) == task.unassigned:
        raise ValueError("Uncovered or overlapping construction interface")
    scope = reference.roles(encoded, rows)
    if scope["domains"] != task.domains:
        raise ValueError("Formal target domains changed")
    policy = formal_contract.obligations(task)
    for x in policy["excluded_sources"]:
        if any(x in group for group in scope["permitted"].values()):
            raise ValueError("Excluded source in reference predictor")
    return {
        "interface": free["family"] if free else direct[1]["mode"],
        "assumptions": direct[1]["assumptions"] if direct else [],
        "graph": evidence.public(encoded, rows),
        "permitted": scope["permitted"],
    }


def packet(path: Path, bindings: dict) -> tuple[str, list[dict], dict]:
    """Take an isolated pair of files. No parsing of prose to select the method."""
    if {p.name for p in path.iterdir()} != {"proposer_prompt.txt", "train.json"}:
        raise ValueError("Expected an isolated public document and train.json")
    raw, rows = release.packet(path)
    source = sha256(raw.encode()).hexdigest()
    if source not in bindings:
        raise ValueError(f"Unreviewed public document {source}")
    task, citations, review = bindings[source]
    _citations(task, raw, citations)
    text = task.encode(source)
    return (
        text,
        rows,
        {
            "source_sha256": source,
            "semantics": content_hash(task.model_dump()),
            "training": content_hash(rows),
            "public": content_hash([text, rows]),
            "events": len(rows),
            "curves": len(task.domains) * len(rows),
            "citations": citations,
            "review": review,
            **_check(task, text, rows),
        },
    )


def prepare(root: Path, public: Path, config: Path = CATALOG) -> dict:
    """Validate and pin the whole roster before any fit. Resume only identical runs."""
    cold.separate(root, [public, config])
    bindings = catalog(config)
    if public.is_symlink() or root.is_symlink():
        raise ValueError("Unexpected link")
    paths = sorted(public.iterdir())
    if not paths or not all(p.is_dir() and not p.is_symlink() for p in paths):
        raise ValueError("Expected public packet directories")
    dest = root / "compiled"
    with _lock(root):
        if dest.is_symlink():
            raise ValueError("Unexpected link")
        dest.mkdir(exist_ok=True)
        roster = {p.name: packet(p, bindings) for p in paths}
        if {x.name for x in dest.iterdir()} - roster.keys():
            raise ValueError("Unexpected compiled task")
        specs = {k: v for k, (_, _, v) in roster.items()}
        if len({v["public"] for v in specs.values()}) != len(specs):
            raise ValueError("Duplicate document and training set")
        pin = locks.pin(
            root,
            {"catalog": content_hash(release.read_json(config)), "tasks": specs},
            {
                "compiler": content_hash(Path(__file__).read_text()),
                "evidence": evidence.identity(),
                "reference": content_hash(Path(reference.__file__).read_text()),
            },
        )
        for name, (text, rows, spec) in roster.items():
            output = dest / name
            order_control._write(output, text, rows)
            if content_hash(list(release.packet(output))) != spec["public"]:
                raise ValueError("Training data changed during compilation")
        return sealed_write(
            root / "review.json",
            {
                "plan": pin,
                "tasks": specs,
                "training_only": True,
                "documents": len({s["source_sha256"] for s in specs.values()}),
                "semantics": len({s["semantics"] for s in specs.values()}),
                "events": sum(s["events"] for s in specs.values()),
                "curves": sum(s["curves"] for s in specs.values()),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    args = parser.parse_args()
    record = prepare(args.root, args.public, args.catalog)
    print(
        {
            "variants": len(record["tasks"]),
            **{k: v for k, v in record.items() if k != "tasks"},
        }
    )
