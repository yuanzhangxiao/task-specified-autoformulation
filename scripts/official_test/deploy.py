"""Deploy only verified source files, fitted rules and permissible schedules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import freeze, requests
from scripts.formal_evaluation import identity as ids
from scripts.orion_grouped.cold import separate

from .design import design


def install(dest: Path, allowed: dict[str, Path]) -> None:
    """Permit a verified partial deployment to resume. Fail on any extra file."""
    if dest.is_symlink():
        raise ValueError("Linked deployment")
    for p in dest.rglob("*"):
        if p.is_symlink() or (
            not p.is_dir() and str(p.relative_to(dest)) not in allowed
        ):
            raise ValueError("Unexpected member of numerical deployment")
    for name, source in sorted(allowed.items()):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Invalid release path")
        target = dest / name
        expected = ids.sha(source)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.parent / ".deploy-part"
            if tmp.is_symlink():
                raise ValueError("Linked partial file")
            copyfile(source, tmp)
            if ids.sha(tmp) != expected:
                raise ValueError("Copy in progress changed")
            tmp.replace(target)
        if ids.sha(target) != expected:
            raise ValueError("Changed deployment")


def check_batch(spec: dict, method: dict, public: dict) -> None:
    if public["split"] != "test" or any(
        len(rows) != spec["events_per_variant"] for rows in public["batch"].values()
    ):
        raise ValueError("Require complete test batch")
    requests.schedules(method, public)


def deploy(source: Path, schedules: Path, expected: str, root: Path) -> dict:
    """The supplied request is the only new data used by the numerical process."""
    separate(root / "predictor", [source, schedules])
    spec = design()
    method = freeze.load(source, spec["method"])
    if method["models"] != spec["archive"]:
        raise ValueError("Unregistered models")
    check_batch(spec, method, ids.read(schedules, expected))
    code = {k: ids.PROJECT / k for k in method["files"]}
    for file in (*ids.HERE.glob("*.py"), ids.RULES):
        code[str(file.relative_to(ids.PROJECT))] = file
    models = {k: source / k for k in ("method.json", "MODELS.zip")}
    packet = {
        **code,
        **{"method/" + k: v for k, v in models.items()},
        "requests.json": schedules,
    }
    with _lock(root / "delivery"):
        install(root / "method", models)
        install(root / "predictor", packet)
        freeze.load(root / "predictor/method", spec["method"])
        ids.read(root / "predictor/requests.json", expected)
        return ids.write(
            root / "delivery/receipt.json",
            {
                "method": spec["method"],
                "request": expected,
                "split": "test",
                "code_files": len(code),
                "allowed": sorted(packet.keys() - code.keys()),
                "installer": ids.sha(Path(__file__)),
            },
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("method", "requests", "root"):
        ap.add_argument("--" + n, type=Path, required=True)
    ap.add_argument("--expect-requests", required=True)
    a = ap.parse_args()
    print(json.dumps(deploy(a.method, a.requests, a.expect_requests, a.root), indent=2))


if __name__ == "__main__":
    main()
