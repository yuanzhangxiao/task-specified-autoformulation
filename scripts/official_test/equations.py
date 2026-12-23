"""Check the published primary equations by a second RK tableau, without labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import freeze, issue, requests
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped.cold import separate
from scripts.protected_rehearsal import detached
from scripts.validation_review import replay

from .design import DESIGN, design

PINS = ids.PROJECT / "configs/phase_c_heldout_forecasts_v1.json"
FORECAST = "b06175c08b5411afe16c77c30ef3b9040e9e1e419f4023799aca778277a22366"


def registered() -> dict:
    if ids.sha(PINS) != FORECAST:
        raise ValueError("Wrong pre-score registration")
    pins = json.loads(PINS.read_bytes())
    d = design()
    if pins["design"] != DESIGN or any(pins[k] != d[k] for k in pins.keys() & d.keys()):
        raise ValueError("Pre-score identities disagree")
    return pins


def _run(stage: Path, key: str, folder: Path, item: dict, rows: list, records: list):
    """Give a worker one numerical rule and its six schedules."""
    tag = item["binding"]["public"]
    return locks.stage(
        stage, tag, key, lambda: replay._check(folder, item, rows, records)
    )


def verify(root: Path, out: Path, workers: int) -> dict:
    separate(out, [root / "method", root / "intake", root / "issued"])
    pins = registered()
    method = freeze.load(root / "method", pins["method"])
    req = ids.read(root / "intake/public/requests.json", pins["request"])
    issued = ids.read(root / "issued/predictions.json", pins["predictions"])
    if req["split"] != "test":
        raise ValueError("Wrong split")
    issue.validate(method, req, issued)
    designs = requests.schedules(method, req)
    with _lock(out), TemporaryDirectory(dir=out) as td:
        seal = ids.write(
            out / "plan.json",
            {
                "forecast": FORECAST,
                "code": ids.sha(Path(__file__)),
                "tableau": ids.sha(Path(replay.__file__)),
            },
        )
        detached.unpack(root / "method/MODELS.zip", Path(td), method["manifest"])
        jobs = {}
        for name, item in method["tasks"].items():
            tag = item["binding"]["public"]
            jobs[name] = (
                out,
                seal[ids.DIGEST],
                Path(td) / tag,
                item,
                designs[tag],
                issued["predictions"][tag],
            )
        records = execute(_run, jobs, workers)
        for name, value in records.items():
            item = method["tasks"][name]
            tag = item["binding"]["public"]
            if (
                value["public"] != tag
                or value["selection"] != item["binding"]["selection"]
                or len(value["alternate_gap_sd"]) != len(designs[tag])
                or any(
                    r["model"] != value["model"] or r["fallback"]
                    for r in issued["predictions"][tag]
                )
            ):
                raise ValueError("Changed numerical binding")
        return ids.write(
            out / "equations.json", {"plan": seal[ids.DIGEST], "records": records}
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", default=1, type=int)
    args = ap.parse_args()
    summary = verify(args.root, args.out, args.workers)
    values = [x for e in summary["records"].values() for x in e["alternate_gap_sd"]]
    print(
        json.dumps(
            {
                "equations": summary[ids.DIGEST],
                "events": len(values),
                "largest_alternate_difference_sd": max(values),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
