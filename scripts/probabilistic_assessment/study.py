"""Two-stage, roster-independent evaluation on anonymized synthetic panels."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.constructed_assessment import task
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage

from . import evidence
from .__main__ import bind
from .posterior import Prior


def manifest(folder: Path, digest: str) -> dict[str, str]:
    roster = storage.read(folder / "manifest.json", digest)
    if not isinstance(roster, dict) or not roster or (folder / "public").is_symlink():
        raise ValueError("Invalid study manifest")
    for name, sha in roster.items():
        if not re.fullmatch("[a-f0-9]{24}", name) or (
            ids.sha(folder / "public" / (name + ".json")) != sha
        ):
            raise ValueError("Invalid public packet")
    return roster


def _forecast(packet: dict, cfg: dict):
    t = task.prepare(packet, cfg)
    # A simulation convention in measurement units. Deployment requires explicit input.
    prior = Prior((1 / 3, 1 / 3, 1 / 3), t.d.sd, 0.5 * t.d.sd)
    return t, evidence.issue(t, prior, cfg)


def _one(args):
    folder, root, name, sha, pin, commit, outcome = args

    def issue():
        p = storage.read(folder / "public" / (name + ".json"), sha)
        return _forecast(p, task.settings())[1].record()

    def assess():
        p = storage.read(folder / "public" / (name + ".json"), sha)
        cfg = task.settings()
        t, forecast = _forecast(p, cfg)
        ids.write(
            root / "issued" / (name + ".json"),
            {
                "plan": content_hash([pin, name, sha]),
                "value": locks.plain(forecast.record()),
            },
        )
        return evidence.evaluate(t, forecast, t.outcome(outcome), cfg)

    if commit is None:
        stage, key, fn = "issued", content_hash([pin, name, sha]), issue
    else:
        stage, key, fn = "decisions", content_hash([commit, name]), assess
    dest = root / stage
    locks.stage(dest, name, key, fn)
    return name, ids.sha(dest / (name + ".json"))


def _match(root: Path, bank: str, pin: str, members: dict) -> None:
    receipt = storage.read(root / "bank.json", bank)
    rows = {}
    for name in members:
        rows[name] = ids.sha(root / "issued" / (name + ".json"))
    ids.check(receipt, content_hash({"plan": pin, "rows": rows}))


def run(
    stage: str,
    folder: Path,
    root: Path,
    digest: str,
    workers: int = 1,
    bank: str | None = None,
    outcomes: str | None = None,
) -> dict:
    """An assessment requires the whole issued bank and the raw B commitment."""
    if stage not in ("issue", "assess") or (bank is not None, outcomes is not None) != (
        (stage == "assess",) * 2
    ):
        raise ValueError("Supply --bank and --outcomes only and together for assess")
    if folder.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        folder.resolve()
    ):
        raise ValueError("Keep data and the assessment in separate folders")
    roster = manifest(folder, digest)
    with _lock(root):
        pin = bind(root, task.settings(), {"manifest": digest}, extra=("study",))
        data = {}
        link = None
        if bank is not None:
            _match(root, bank, pin, roster)
            data = storage.read(folder / "b.json", outcomes)
            ids.exact(data, set(roster))
            link = ids.write(
                root / "release.json", {"bank": bank, "outcomes": outcomes}
            )[ids.DIGEST]
        name = "decisions" if bank else "issued"
        (root / name).mkdir(exist_ok=True)
        args = [
            (folder, root, i, roster[i], pin, link, data.get(i)) for i in sorted(roster)
        ]
        artifact = "results" if bank else "bank"
        path = root / (artifact + ".json")
        rows = dict(storage.parallel(_one, args, workers))
        ids.write(path, {"plan": link or pin, "rows": rows})
        return {artifact: ids.sha(path), "count": len(rows)}


def decisions(root: Path, digest: str):
    """Only previously committed decisions may be joined to evaluation labels."""
    index = storage.read(root / "results.json", digest)
    link = ids.read(root / "release.json", index["plan"])
    bank = storage.read(root / "bank.json", link["bank"])
    ids.check(index, content_hash({"plan": link[ids.DIGEST], "rows": index["rows"]}))
    ids.exact(index["rows"], set(bank["rows"]))
    result = {}
    for key, sha in index["rows"].items():
        if not re.fullmatch("[a-f0-9]{24}", key):
            raise ValueError("Invalid record identity")
        case = storage.read(root / "decisions" / (key + ".json"), sha)
        ids.check(
            case,
            content_hash(
                {"plan": content_hash([index["plan"], key]), "value": case["value"]}
            ),
        )
        result[key] = case["value"]
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["issue", "assess"])
    cli.add_argument("--folder", required=True, type=Path)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--digest", required=True, help="Manifest SHA-256")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--bank")
    cli.add_argument("--outcomes")
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))


if __name__ == "__main__":
    main()
