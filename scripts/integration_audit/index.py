"""Index the pre-audit Python sources and their static dependencies, read-only.

Reachability is for triage. A transitive import does not show that a check is
called or acted on. Dynamic imports, subprocesses and runtime dispatch require
additional review. Never import, run or deserialize the indexed source.
"""

from __future__ import annotations

import ast
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

BASE = "1029e6711500910a88b07f52c9c71c0c7f094d54"
ROOT = Path(__file__).resolve().parents[2]
SCOPES = ("scripts", "src/autoformalism", "tests")
# These roots are alternatives and extensions, not one sequence of imports.
ROOTS = {
    "formal": ("scripts.protected_rehearsal.connected", "scripts.phase_c_run.rollout"),
    "discovery": (
        "scripts.model_discovery.pipeline",
        "scripts.model_discovery.forecast",
    ),
    "library": ("scripts.function_revision.runner", "scripts.function_revision.deploy"),
    "routed": ("scripts.protected_functions.single",),
    "combined": ("scripts.robust_transfer.single",),
}


def _git(*args: str, data: str | None = None) -> list[str]:
    return subprocess.run(
        ["git", *args], cwd=ROOT, input=data, check=True, capture_output=True, text=True
    ).stdout.splitlines()


def snapshot() -> dict[str, str]:
    """Reject any change to the named snapshot. Allow unrelated new modules."""
    items = {}
    for row in _git("ls-tree", "-r", BASE, "--", *SCOPES):
        meta, name = row.split("\t", 1)
        if name.endswith(".py"):
            if (ROOT / name).is_symlink() or not (ROOT / name).is_file():
                raise ValueError(f"Missing or linked source {name}")
            items[name] = meta.split()[-1]
    actual = _git("hash-object", "--stdin-paths", data="\n".join(items) + "\n")
    for (name, pin), found in zip(items.items(), actual, strict=True):
        if found != pin:
            raise ValueError(f"Review the change to {name} before reusing the audit")
    return items


def module(path: str) -> str:
    return (
        path.removeprefix("src/")
        .removesuffix(".py")
        .replace("/", ".")
        .removesuffix(".__init__")
    )


@dataclass(frozen=True)
class Source:
    name: str
    references: set[str]
    definitions: dict[str, int]


def parse(path: str, text: str) -> Source:
    """Include references in function bodies, even if a branch was never taken."""
    name = module(path)
    pkg = name if path.endswith("/__init__.py") else name.rpartition(".")[0]
    tree = ast.parse(text, filename=path)
    refs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            refs.update(v.name for v in node.names)
        if isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                pieces = pkg.split(".")
                parts = pieces[: len(pieces) + 1 - node.level]
                parent = ".".join(parts + ([parent] if parent else []))
            refs.add(parent)
            refs.update(parent + "." + v.name for v in node.names)
    defs = {}

    def visit(items, qual):
        for v in items:
            if isinstance(v, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs.setdefault(qual + v.name, v.lineno)
                if isinstance(v, ast.ClassDef):
                    visit(v.body, qual + v.name + ".")

    visit(tree.body, "")
    return Source(name, refs, defs)


def closure(graph: dict[str, set[str]], seeds: tuple[str, ...]) -> set[str]:
    """Static transitive references in a closed local module universe."""
    if not set(seeds) <= graph.keys():
        raise ValueError("Missing audit root")
    seen = set(seeds)
    todo = list(seeds)
    while todo:
        fresh = graph[todo.pop()] - seen
        todo.extend(fresh)
        seen.update(fresh)
    return seen


def index(files: dict[str, str]) -> tuple[dict, dict]:
    """Inventory every source, even modules outside all manual decision traces."""
    sources = {name: parse(name, (ROOT / name).read_text()) for name in files}
    prod = {v.name for k, v in sources.items() if not k.startswith("tests/")}
    graph = {v.name: prod & v.references for v in sources.values() if v.name in prod}
    for k in prod:
        prefix = k.rpartition(".")[0]
        while prefix:
            if prefix in prod:
                graph[k].add(prefix)
            prefix = prefix.rpartition(".")[0]
    reach = {k: closure(graph, roots) for k, roots in ROOTS.items()}
    tested = defaultdict(set)
    for k, v in sources.items():
        if k.startswith("tests/"):
            for dest in prod & v.references:
                tested[dest].add(k)
    rows = {}
    for k, v in sources.items():
        if k.startswith("tests/"):
            continue
        rows[k] = {
            "module": v.name,
            "object": files[k],
            "symbols": len(v.definitions),
            "referencing_tests": len(tested[v.name]),
            "explicit_or_package_imports": len(graph[v.name]),
            **{name: v.name in seen for name, seen in reach.items()},
        }
    return sources, rows
