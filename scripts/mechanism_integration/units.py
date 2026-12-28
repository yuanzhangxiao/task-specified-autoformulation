"""Apply the optional one-scale check to a sealed set of linked sensor records."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import units
from scripts.verification_feedback import revise

from . import pools


def run(root: Path, pin: str, *, verify: bool = False) -> str:
    """Reconcile fits, roles, signs and the nested order bound across the panel."""
    folder = root / "physical"
    order = ids.read(folder / "orders.json", pin)
    roster = ids.read(folder / "manifest.json", order["sensors"])
    if roster["mapping"].keys() != order["mapping"].keys() or not roster["mapping"]:
        raise ValueError("Incomplete panel")
    target = root / "unit_audit"
    if target.is_symlink():
        raise ValueError("Linked result folder")
    results = {}
    with _lock(target):
        for member in sorted(roster["mapping"], reverse=verify):
            m, k = member.split("/")
            if any(s in {"", ".", ".."} or Path(s).name != s for s in (m, k)):
                raise ValueError("Invalid group")
            src = pools.location(folder, m, k)
            legacy = ids.read(src / "compatibility.json", order["mapping"][member])
            tag = roster["mapping"][member]
            if legacy["sensors"] != tag:
                raise ValueError("Unmatched sensor panels")
            row = units.run(src, tag, pools.location(target, m, k), verify=verify)
            if (
                legacy["mapping"] != row["mapping"]
                or legacy["models"].keys() != row["models"].keys()
            ):
                raise ValueError("Unmatched fits")
            for key, current in row["models"].items():
                older = legacy["models"][key]
                if older["status"] != current["status"]:
                    raise ValueError("Unpaired audit")
                if current["status"] != "ready":
                    continue
                for sensor, data in current["sensors"].items():
                    ref = older["sensors"][sensor]
                    if data["coordinates"].keys() != set(ref["eligible"]):
                        raise ValueError("Changed witnesses")
                    for z, detail in data["coordinates"].items():
                        for method in ("fixed", "relaxed"):
                            if detail[method] is None:
                                continue
                            q = ref["coordinates"][z][method]
                            lower = Fraction(
                                q["directions"]["increasing"]["exact_error"]
                            )
                            if lower > Fraction(detail[method]["error"]["exact"]):
                                raise ValueError("A positive gain must be monotone")
            results[member] = row[ids.DIGEST]
            print(member, results[member], flush=True)
        return revise.record(
            target,
            "manifest",
            {
                "orders": pin,
                "mapping": results,
                "method": units.source(),
                "implementation": ids.sha(Path(__file__)),
            },
            verify,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
