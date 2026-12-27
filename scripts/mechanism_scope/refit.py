"""Recreate both registered fitting arms in a fresh directory for a paired audit."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import study

from .reading import PUBLIC_NOMINATIONS, SOURCES

MATCHED = "fdcbc8cfcce0266dcacf7d76cea96da339ec92beb5c2a499feb7357ea0d3cefd"


def run(base: Path, folder: Path, workers: int, verify: bool = False) -> str:
    """Fail closed on any change of inputs, work, results or eligible candidates."""
    if folder.resolve() == (base / SOURCES).resolve():
        raise ValueError("Supply a separate experiment directory")
    cases = study.enroll(base, base / SOURCES, PUBLIC_NOMINATIONS)
    actual = study.fit_cases(folder, cases, PUBLIC_NOMINATIONS, workers, verify)
    if actual != MATCHED:
        raise ValueError(f"Different fitted results {actual}")
    study.load_fits(folder, cases, MATCHED, PUBLIC_NOMINATIONS)
    return ids.write(
        folder / "matched.json",
        {
            "fit": actual,
            "source": ids.sha(Path(__file__)),
            "public": PUBLIC_NOMINATIONS,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    print(run(a.base, a.folder, a.workers, a.verify))
