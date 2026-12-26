"""Recreate public nominations and fit full training packets. No schedule inputs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import issue, nominate, trials
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.hypothesis_selection import selection

from . import bounds, compose, requirements, search

READING = "df7e6611b423e0a8925defb5a7f68102f4c29e7280c269cff1da1504935157d9"
PRIOR = "6d4393deda7c05e8bba3ea1bfc1780f46365b2385ae4cde0bcaf62ace887e9ff"
DOCUMENT = ids.PROJECT / "docs/PHASE_C_JOINT_CONSTRUCTION_PLAN.md"


@dataclass(frozen=True)
class Sources:
    original: trials.Study
    selection: Path
    root: Path

    @classmethod
    def at(cls, base: Path, dest: Path):
        return cls(
            trials.Study(
                base / "orion-expansion-pilot-20261226",
                base / "orion-route-replay-20261226",
                base / "feedback-paths-20261226",
            ),
            base / "hypothesis-selection-20261226",
            dest,
        )

    def protocol(self):
        """The old fitter's numerical budget and implementation are pinned."""
        return {
            "method": "joint-1",
            "document": ids.sha(DOCUMENT),
            "comparison": selection.FITS,
            "previous": PRIOR,
            "reading": READING,
            "original": trials.protocol(),
            "structures": search.STRUCTURES,
            "code": {
                p.name: ids.sha(p)
                for p in (
                    Path(__file__),
                    *(
                        Path(m.__file__)
                        for m in (bounds, compose, requirements, search)
                    ),
                )
            },
        }


def full_entries(tasks: dict, owners: dict) -> list[str]:
    expected = list(range(16))
    labels = sorted(f"{c}/full" for c in owners)
    if not owners or any(tasks[key]["fit_indices"] != expected for key in labels):
        raise ValueError("Require all sixteen fitting events per task")
    return labels


def nominations(src: Sources, persist: bool = True) -> list[tuple]:
    """Only published training, fixed Qwen offers and the shared parent enter J."""
    study = src.original
    table, briefs, parents = study.load()
    root = src.root / "fits"
    protocol = src.protocol()
    header = ids.content_hash(protocol)
    if persist:
        ids.write(root / "plan.json", protocol)
    pin = issue.frozen(study, selection.FITS)["offers"]
    offers = ids.read(study.folder / "proposals.json", pin)["records"]
    book = ids.read(src.selection / "readings.json", READING)["consensus"]
    meta = read_json(study.pilot / "intake.json")["packets"]
    jobs = []
    for key in full_entries(table["tasks"], briefs):
        code = key.split("/")[0]
        packet = table["tasks"][key]["intake"]
        public = study.pilot / "intake" / packet
        files = meta[packet]["files"]
        for name in ("train.json", "observation.json"):
            if ids.sha(public / name) != files[name]:
                raise ValueError("Training or measurement assumptions changed")
        law = read_seal(public / "observation.json")
        if law["percent"] != 0 or law["post_start_errors"] != "none":
            raise ValueError("This study requires clean event observations")
        brief = briefs[code]
        parent = parents[key]["parent"]
        data, base, series = study.training(key, brief, parent)
        rows = series["rows"]
        if len(rows) != 16:
            raise ValueError("Partial training data")
        ds, deterministic, arms = nominate.deterministic(brief, data, base)
        q, _, _ = nominate.hybrid(brief, deterministic, arms, offers[code])
        seeds = {k: o.model for k, o in q.items() if not o.start}
        reading = book[code]
        options, proof = search.nomination(
            brief, ds, reading["claims"], seeds, rows, clean=True
        )
        report = locks.plain(
            {
                "plan": header,
                "key": key,
                "parent": parent,
                "packet": packet,
                "reading": reading,
                "settings": data.info,
                "evidence": proof,
                "coverage": requirements.coverage(brief, reading),
                "slots": {k: asdict(opt) for k, opt in options.items()},
            }
        )
        question = ids.content_hash(report)
        if persist:
            ids.write(root / key / "nominations.json", report)
        print(key, len(options), "slots", proof["counts"], flush=True)
        jobs.append((src, key, brief, parent, options, question))
    return jobs


def fit_one(work):
    src, key, brief, parent, options, question = work
    root = src.root / "fits" / key
    with _lock(root):
        data, _, _ = src.original.training(key, brief, parent)
        trials_done = {}
        for slot, opt in options.items():
            rec = trials.one(root, brief, data, opt, question, slot)
            trials_done[slot] = rec[ids.DIGEST]
        result = ids.write(
            root / "roster.json",
            {"key": key, "nominations": question, "trials": trials_done},
        )
    print("Complete", key, len(options), flush=True)
    return key, result[ids.DIGEST]


def run(src: Sources, workers: int):
    if not 1 <= workers <= 4:
        raise ValueError("Choose one to four workers")
    jobs = nominations(src)
    with ProcessPoolExecutor(workers) as pool:
        done = dict(pool.map(fit_one, jobs))
    return ids.write(
        src.root / "fits/manifest.json",
        {"plan": ids.content_hash(src.protocol()), "tasks": done},
    )[ids.DIGEST]


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    src = Sources.at(args.base, args.study)
    if args.preview:
        nominations(src, False)
    else:
        print(run(src, args.workers))


if __name__ == "__main__":
    cli()
