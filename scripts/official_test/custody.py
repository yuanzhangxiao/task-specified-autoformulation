"""Authorize the one registered test release and separate questions from answers.

Run preflight before preparing the release. This module never calls a predictor.
Individual reference checks are resumable. A completed release is read-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.benchmarks.phase_c_release import SPEC_PATHS
from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.staged_topology import content_hash
from scripts import prepare_formal_validation as development
from scripts.coupled_revision.audit import panel_id
from scripts.formal_evaluation import freeze, requests
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.orion_grouped import cold

from . import design, reference


def _code() -> dict:
    paths = [Path(__file__), Path(development.__file__), Path(design.__file__)]
    paths.append(Path(reference.__file__))
    return {p.name: ids.sha(p) for p in paths}


def _sources(spec: dict, method: dict, source: Path, dev: Path) -> dict:
    """Authenticate release, calibration scales and private generator inputs."""
    cells = development._roster(dev, spec["development"], method)
    raw = read_seal(dev / "plan.json")
    if content_sha256(raw) != spec["development_plan"]:
        raise ValueError("Different development design")
    for family, relative in SPEC_PATHS.items():
        if ids.sha(source / relative) != raw["private_spec_sha256"][family]:
            raise ValueError("Different reference system")
    for c in cells:
        name = c["cell"]
        folder = dev / "public" / name
        if Path(name).name != name or folder.is_symlink():
            raise ValueError("Invalid public source")
        for key in development.FILES:
            if ids.sha(folder / key) != c["files"][f"public/{name}/{key}"]:
                raise ValueError("Changed development release")
        if ids.sha(folder / "proposer_prompt.txt") != method["tasks"][name]["document"]:
            raise ValueError("Mismatched presentation")
    sd = {}
    for case in design.BASINS:
        name = design.basin_name(case, 0)
        training = read_seal(dev / "public" / name / "train.json")
        sd[case] = float(np.std([r["targets"]["h_down"] for r in training["rows"]]))
        if not np.isclose(
            sd[case], method["tasks"][name]["scales"]["h_down"], rtol=1e-14, atol=0
        ):
            raise ValueError("Clean calibration disagrees with training")
    return sd


def _check_bindings(spec: dict, method: dict, source: Path) -> None:
    """Check all 24 projections and four basin presentations before simulation."""
    names = []
    for label, condition in design.protocols(spec):
        for name, obj in design.projections(label, condition, source):
            binding = method["tasks"][name]["binding"]
            channels = binding["formal"]["channels"]
            role = {
                "external_input": "external_inputs",
                "target": "targets",
                "auxiliary": "auxiliaries",
            }
            want = [(c["name"], c["role"]) for c in channels]
            if [(c.public_name, role[c.role]) for c in obj.channels] != want:
                raise ValueError("Changed projection order or roles")
            names.append(name)
    names.extend(design.basin_name(c, j) for c in design.BASINS for j in range(2))
    if (
        sorted(names) != sorted(method["tasks"])
        or len(names) != spec["variants"]
        or len(design.storms(spec["detention"])) != spec["events_per_variant"]
    ):
        raise ValueError("Incomplete experiment design")


def preflight(method_dir: Path, source: Path, dev: Path) -> tuple[dict, dict, dict]:
    spec = design.design()
    method = freeze.load(method_dir, spec["method"])
    if method["models"] != spec["archive"]:
        raise ValueError("Different model archive")
    sd = _sources(spec, method, source, dev)
    _check_bindings(spec, method, source)
    pin = {
        "split": "test",
        "method": spec["method"],
        "development": spec["development"],
        "design": design.DESIGN,
        "clean_training_sd": sd,
        "custodian": _code(),
    }
    return spec, method, pin


def _validate(panels: dict, spec: dict, method: dict) -> dict:
    """Verify count, order and full numeric equality of paired presentations."""
    if not panels or panels.keys() != method["tasks"].keys():
        raise ValueError("Unexpected roster")
    ids_expected = [design.neutral(i) for i in range(spec["events_per_variant"])]
    totals = {"variants": len(panels), "events": 0, "histories": 0, "scored_samples": 0}
    seen = {}
    for name, rows in panels.items():
        task = method["tasks"][name]
        if [r["trajectory_id"] for r in rows] != ids_expected:
            raise ValueError("Unexpected order or number of events")
        group = task["panel"]
        fp = panel_id(rows)
        if seen.setdefault(group, fp) != fp:
            raise ValueError("Paired presentations have different numeric data")
        for r in rows:
            if r["targets"].keys() != task["scales"].keys():
                raise ValueError("Wrong test target roles")
            totals["events"] += 1
            totals["histories"] += len(r["targets"])
            totals["scored_samples"] += (len(r["time"]) - 1) * len(r["targets"])
    totals["panels"] = len(seen)
    if any(v != spec[k] for k, v in totals.items()):
        raise ValueError("Sample counts differ from registration")
    return {**totals, "observed_panels": len(set(seen.values()))}


def _inventory(private: Path) -> dict[str, str]:
    files = {}
    for path in sorted(private.rglob("*")):
        if path.is_symlink():
            raise ValueError("Linked reference member")
        if path.is_file():
            files[path.relative_to(private).as_posix()] = ids.sha(path)
    return files


def _resume(out: Path, key: str) -> dict:
    """Check stored files. Never repair a changed or incomplete published set."""
    row = read_json(out / "commitments.json")
    ids.read(out / "commitments.json", row[ids.DIGEST])
    if row["plan"] != key or row["files"] != _inventory(out / "private"):
        raise ValueError("Changed publication or reference data")
    ids.read(out / "private/outcomes.json", row["outcomes"])
    ids.read(out / "public/requests.json", row["request"])
    return row


def publish(
    method_dir: Path,
    source: Path,
    dev: Path,
    out: Path,
    expected: str,
    workers: int,
) -> dict:
    cold.separate(out, [method_dir, source, dev])
    spec, method, plan = preflight(method_dir, source, dev)
    if content_hash(plan) != expected or workers not in range(1, 17):
        raise ValueError("Unregistered release or invalid number of workers")
    if any(p.is_symlink() for p in (out, out / "private", out / "public")):
        raise ValueError("Invalid release boundary")
    with _lock(out):
        ids.write(out / "plan.json", plan)
        if (out / "commitments.json").exists():
            return _resume(out, expected)
        private = out / "private"
        private.mkdir(mode=0o700, exist_ok=True)
        if private.stat().st_mode & 0o077:
            raise ValueError("Restrict access to reference data")
        for path in private.rglob("*"):
            if path.is_symlink():
                raise ValueError("Linked checkpoint")
        panels, audits = reference.reserved(
            spec, source, private / "reserved", expected, workers
        )
        basins, basin_checks = reference.basins(
            spec, plan["clean_training_sd"], private / "basin", expected, workers
        )
        panels.update(basins)
        counts = _validate(panels, spec, method)
        schedule, answers = requests.separate(method, "test", panels)
        facts = ids.write(
            private / "checks.json",
            {"plan": expected, "references": audits, "basins": basin_checks},
        )
        # Preserve per-presentation source rows for the separate audit.
        for name, batch in panels.items():
            ids.write(private / "source" / f"{name}.json", {"rows": batch})
        if plan != preflight(method_dir, source, dev)[2]:
            raise ValueError("Sources changed during generation")
        answer = ids.write(private / "outcomes.json", answers)
        req = ids.write(out / "public/requests.json", schedule)
        return ids.write(
            out / "commitments.json",
            {
                "split": "test",
                "method": spec["method"],
                "plan": expected,
                "request": req[ids.DIGEST],
                "outcomes": answer[ids.DIGEST],
                "checks": facts[ids.DIGEST],
                **counts,
                "files": _inventory(private),
            },
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("preflight", "prepare"))
    for option in ("method", "source", "development"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--expect-plan")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    common = args.method, args.source, args.development
    if args.operation == "preflight":
        plan = preflight(*common)[2]
        print(json.dumps({"design": design.DESIGN, "plan": content_hash(plan)}))
    else:
        if not args.expect_plan or not args.out:
            p.error("Preparation requires --expect-plan and --out")
        record = publish(*common, args.out, args.expect_plan, args.workers)
        print(json.dumps({k: v for k, v in record.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
