"""Score available public-reading batches on receipt. Never submit work."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import probe_policy_language as probe
from scripts import report_role_reader as report
from scripts import run_role_reader as trial
from scripts import score_role_reader as analysis


def ready(path: Path, fetch: bool) -> bool:
    """Fetch only the completed job for this immutable manifest."""
    transport = trial.study.transport
    if not (path / "generate.json").exists():
        raise ValueError("Missing request manifest")
    if any(v["status"] == "pending" for v in transport.audit(path).values()):
        if not fetch:
            return False
        controller = trial.study.controller
        state = controller.remote_status(path)
        print(path.name, state, flush=True)
        if state in {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "UNCONFIRMED"}:
            return False
        if state != "COMPLETED":
            raise RuntimeError(f"{path} ended with {state}")
        transport.remote(path, "fetch")
    trial.study.cohort.complete(path)
    return True


def finish(root: Path, parent: Path, folder: Path, *, fetch: bool = False) -> dict:
    """Resume locally from either or both completed studies."""
    language = ready(root / "language", fetch)
    if language:
        cases = json.loads((root / "transfer-checks.json").read_text())["cases"]
        path = root / "language"
        probe.assess(path, cases, probe.prepare(path, cases))
    roles = ready(root / "roles", fetch)
    cases = trial.study.cohort.pairs(folder)
    analysis.score(
        root, cases, parent, parent / "support-review.json", direct_only=not roles
    )
    result = root if roles else root / "direct"
    page = report.render(result, parent / "kind-first")
    return {"roles_complete": roles, "language_complete": language, "report": str(page)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.ROOT)
    cli.add_argument("--parent", type=Path, default=trial.study.ROOT)
    cli.add_argument("--folder", type=Path, default=trial.study.cohort.REWRITES)
    cli.add_argument("--fetch", action="store_true")
    args = cli.parse_args()
    print(
        json.dumps(
            finish(args.root, args.parent, args.folder, fetch=args.fetch), indent=2
        )
    )
