"""Run the December 19 study with its registered library, including child workers."""

import io
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

from autoformalism.rebuttal.prefit_replay import sealed_read

RELEASE = "4e994af9b1524c79e65961d245c3892df67c73bb"
ROOT = Path(__file__).resolve().parents[1]


def _library(folder: Path) -> Path:
    """Use the pinned Python files with today's transfer drivers. No checkout change."""
    src = folder / "src"
    if not src.exists():
        archive = subprocess.run(
            ["git", "archive", "--format=zip", RELEASE, "--", "src/autoformalism"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.PIPE,
        )
        with ZipFile(io.BytesIO(archive.stdout)) as bundle:
            for item in bundle.namelist():
                if item.startswith("src/autoformalism/") and item.endswith(".py"):
                    bundle.extract(item, folder)
    return src


def registered(
    driver: ModuleType,
    root: Path,
    challenge: Path,
    digest: str,
    workers: int = 1,
    *,
    error: str | None = None,
) -> dict:
    """Run the real CLI against the original identity, never a substituted digest."""
    src = _library(challenge / "historical-library")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            driver.__name__,
            "--root",
            str(root),
            "--challenge",
            str(challenge),
            "--sha256",
            digest,
            "--workers",
            str(workers),
        ],
        cwd=ROOT,
        env=os.environ | {"PYTHONPATH": os.pathsep.join([str(src), str(ROOT)])},
        capture_output=True,
        text=True,
    )
    if error is not None:
        assert process.returncode != 0 and f"ValueError: {error}" in process.stderr, (
            process.stderr
        )
        return {}
    assert process.returncode == 0, process.stderr
    return sealed_read(root / "receipt.json")
