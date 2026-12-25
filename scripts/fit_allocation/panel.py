"""Draw new systems in custody. Send only blinded estimation summaries to Qwen."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.orion_constructed import design, mechanism
from scripts.transfer_hybrid import campaign, dependency, draws, records
from scripts.transfer_hybrid.devices import Case

PLAN = Path(__file__).resolve().parents[2] / "docs/PHASE_C_FIT_ALLOCATION_PLAN.md"
REG = "9ca24709b144ccaaf4ec6a13ec93671828b2ce70e54030521912a4d6564e80e5"
BATCHES = ("set-a", "set-b")


def entropy(panel: int) -> int:
    """Seed the four independent repetitions from the registered document."""
    if not 0 <= panel < 4 or ids.sha(PLAN) != REG:
        raise ValueError("Unregistered generation")
    return int(hashlib.sha256(f"{REG}/{panel}".encode("ascii")).hexdigest()[:32], 16)


def fresh(first: int) -> Iterable[Case]:
    for i in (first, first + 1):
        for case in draws.synthetic(entropy(i)):
            # The display label is kept exclusively in the scoring key.
            yield replace(
                case,
                audit=case.audit
                | {"system": f"Panel {i + 1} · {case.audit['system']}", "panel": i},
            )


def install(root: Path, rows: Iterable[Case], count: int, source: dict) -> str:
    """Split the panel into training, future commands and held-out outcomes."""
    cases = {}
    labels = {}
    for case in rows:
        m = case.fitting
        m.split()
        key = ids.content_hash([m.description, m.dt, m.full.x.tolist()])[:24]
        if key in cases:
            raise ValueError("Duplicate training packet")
        name = key + ".npz"
        cases[key] = {
            "training": records.save(
                root / "train" / name, x=m.full.x, y=m.full.y, groups=m.groups
            ),
            "dt": m.dt,
            "description": m.description,
            "command": records.save(root / "command" / name, x=case.future.x),
            "cut": case.future.cut,
            "answers": records.save(root / "vault" / name, y=case.outcome),
        }
        labels[key] = case.audit
    if len(cases) != count or not count:
        raise ValueError("Missing data")
    book = {
        "plan": records.REG,
        "allocation": ids.sha(PLAN),
        "adapter": ids.sha(Path(__file__)),
        "source": source,
        "custody": ids.write(root / "vault/key.json", {"labels": labels})[ids.DIGEST],
        "cases": dict(sorted(cases.items())),
    }
    return ids.write(root / "design.json", book)[ids.DIGEST]


def register(root: Path, pin: str, seen: set[str]) -> dict:
    """Bind a new two-stage campaign to this split and check cross-batch reuse."""
    _, plan, _, requests = campaign.stage(root, pin)
    keys = set(requests.values())
    if len(keys) != len(requests) or keys.intersection(seen):
        raise ValueError("Duplicate public request")
    seen.update(keys)
    return {"design": pin, "states_plan": plan, "relay": dependency.stage(root, plan)}


def prepare(root: Path) -> str:
    index = {}
    seen = set()
    for i, label in enumerate(BATCHES):
        folder = root / label
        source = {
            "start": 2 * i,
            "generator": [
                ids.sha(Path(m.__file__)) for m in (design, mechanism, draws)
            ],
        }
        pin = install(folder, fresh(2 * i), 96, source)
        index[label] = register(folder, pin, seen)
    return ids.write(root / "prospect.json", {"allocation": REG, "batches": index})[
        ids.DIGEST
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(prepare(p.parse_args().root))
