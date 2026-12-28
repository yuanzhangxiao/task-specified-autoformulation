"""Verify a complete sensor roster before computing order witnesses."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import compatibility
from scripts.verification_feedback import revise

from . import pools


def run(root: Path, pin: str, *, verify: bool = False) -> str:
    """One supplement per sealed case. Missing or swapped cases are errors."""
    folder = root / "physical"
    with _lock(folder):
        items = ids.read(folder / "manifest.json", pin)
        fits = ids.read(root / "training/lock.json", items["selection"])["cases"]
        readings = ids.read(folder / "interpretations.json", items["interpretations"])
        cases = {f"{m}/{k}": (m, k, v) for m, d in fits.items() for k, v in d.items()}
        if (
            not cases
            or readings["selection"] != items["selection"]
            or cases.keys() != items["mapping"].keys()
            or cases.keys() != readings["mapping"].keys()
        ):
            raise ValueError("Incomplete roster")
        results = {}
        for name in sorted(cases, reverse=verify):
            m, k, model = cases[name]
            if (
                Path(m).name != m
                or Path(k).name != k
                or m in {".", "..", ""}
                or k in {".", "..", ""}
            ):
                raise ValueError("Ineligible record identifier")
            dest = pools.location(folder, m, k)
            tag = items["mapping"][name]
            record = ids.read(dest / "sensors.json", tag)
            if (
                record["interpretation"] != readings["mapping"][name]
                or record["selection"] != model
                or record["method"] != items["method"]
            ):
                raise ValueError("Different assessment")
            results[name] = compatibility.run(dest, tag, verify=verify)
        return revise.record(
            folder,
            "orders",
            {
                "sensors": pin,
                "mapping": results,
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
