"""Read out the locked level diagnostic over all original training omissions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release, score_panel

from . import isolation, pair_levels, results, score, strict, study, timing_score


def verified(root: Path, paths: list[Path], trial: Path):
    first = study.verified(root / "study", paths)
    second = strict.verified(root / "strict", paths, first)
    saved = sealed_read(trial / "summary.json")
    plan = sealed_read(trial / "plan.json")
    expected = {"study": first["artifact_sha256"], "exact": second["artifact_sha256"]}
    if (
        saved["plan"] != plan["artifact_sha256"]
        or plan["config"] != expected
        or plan["code"]["code"] != content_hash(Path(pair_levels.__file__).read_text())
        or plan["code"]["strict"] != strict.implementation()
    ):
        raise ValueError("Unmatched experiment")
    entries = set()
    for n, folds in second["results"].items():
        for k, d in folds.items():
            prior = sealed_read(root / "strict" / n / k / "isolated.json")
            if prior["artifact_sha256"] != d:
                raise ValueError("Prior changed")
            if prior["primary"]:
                entries.add(n + "/" + k)
    if set(saved["cases"]) != entries:
        raise ValueError("Incomplete experiment")
    return first, saved


def _load_choice(path: Path, record: dict, saved: dict):
    r = sealed_read(path)
    if r["plan"] != saved["plan"] or r["value"] != record:
        raise ValueError("Wrong fit for intervention")
    if record["status"] != "replayed_alternative" or not record["check"]["eligible"]:
        raise ValueError("Unadmitted model")
    if any(
        a > b + pair_levels.fit_protection.ROUND_OFF
        for a, b in zip(record["trial"], record["reference"], strict=True)
    ):
        raise ValueError("Lost an individual level")
    return record["model"]


def run(root: Path, base: Path, paths: list[Path], trial: Path, out: Path):
    stamp, saved = verified(root, paths, trial)
    prev = sealed_read(root / "strict-scores/summary.json")
    with _lock(out):
        pin = locks.pin(
            out,
            {"training": saved["artifact_sha256"], "scores": prev["artifact_sha256"]},
            {
                p.name: content_hash(p.read_text())
                for p in (
                    Path(__file__),
                    Path(timing_score.__file__),
                    Path(score.__file__),
                )
            },
        )
        summaries = {}
        earlier, targets = [], []
        for path in sorted(paths):
            name = path.name
            _, rows = release.packet(path)
            lut = {r["trajectory_id"]: r for r in rows}
            ref = sealed_read(root / "strict-scores" / f"scores-{name}.json")
            if ref["plan"] != prev["plan"]:
                raise ValueError("Unmatched earlier scores")
            source = ref["value"]
            old = source["strict"]
            revised = {k: dict(old[k]) for k in ("events", "checks", "fits")}
            for key, split in stamp["cases"][name].items():
                tag = name + "/" + key
                record = saved["cases"].get(tag)
                if not record or not split["omit"]:
                    continue
                if record["status"] == "replayed_alternative":
                    model = _load_choice(
                        trial / name / key / "audit.json", record, saved
                    )
                    ex, _ = score._load(path, root / "study", base, key, stamp)
                    before = ex["payload"]["choice"]["model"]
                    target = record["target"]
                    if not isolation.verify(before, model, record["check"], target)[
                        "passed"
                    ]:
                        raise ValueError("Changed protected equations")
                    revised["fits"][key] = dict(
                        old["fits"][key], chosen="pair_level_revision"
                    )
                    _, check = timing_score._score_events(
                        model, lut, split["omit"], source, revised, target
                    )
                    if check:
                        revised["checks"][key] = check
                    else:
                        revised["checks"].pop(key, None)
                earlier.extend(old["events"][i] for i in split["omit"])
                targets.extend(revised["events"][i] for i in split["omit"])
            evaluated = score.summarize(revised["events"], revised["fits"]) | {
                "checks": revised["checks"]
            }
            sealed_write(out / f"scores-{name}.json", {"plan": pin, "value": evaluated})
            summaries[name] = evaluated
        return sealed_write(
            out / "summary.json",
            locks.plain(
                {
                    "plan": pin,
                    "actions": dict(
                        Counter(x["status"] for x in saved["cases"].values())
                    ),
                    "affected_events": results._matched(earlier, targets),
                    "panels": {n: v["stats"] for n, v in summaries.items()},
                    "total": score_panel.total(summaries),
                }
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parents", "trial", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    summary = run(args.root, args.parents, args.paths, args.trial, args.out)
    print(summary["actions"], summary["affected_events"])
