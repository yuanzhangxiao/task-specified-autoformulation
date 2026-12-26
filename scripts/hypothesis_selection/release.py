"""Replay locked selections, one schedule and one initial observation at a time."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.feedback_paths import issue, trials
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.route_replay import api

from . import selection
from .selection import ARMS, RULES

ORIGINAL = "d7d93e3cfa60d1a6e40d4c1ceea94a12c64dcd0f5ea9438aa87f37d8179a7270"
LABELS = tuple(f"{rule}/{arm}" for rule in RULES for arm in ARMS)


def plan(choices: str) -> dict:
    return {
        "source": ids.sha(Path(__file__)),
        "selection": choices,
        "historical": ORIGINAL,
        "parents": issue.PARENT_ISSUE,
    }


def predict(
    brief: Brief,
    info: dict,
    receipts: dict,
    selected: dict,
    req: list[dict],
    parent: list[dict],
) -> list[dict]:
    """Share a simulation only if the exact same fitted slot is selected."""
    issue.schedule_only(brief, req)
    order = {r + "/" + a: selected[r][a]["key"] for r in RULES for a in ARMS}
    for label, slot in order.items():
        arm = label.split("/")[1]
        before = info["selected"][arm]
        if not (
            slot in before["qualified"]
            or (slot == "parent" and info["parent_loss"] is not None)
            or slot == before["key"] == "numerical_only"
        ):
            raise ValueError("Chosen trial outside arm")
    tasks = sorted(set(order.values()))
    curves = {}
    # The earlier interface emits a historical reference as well as three
    # requested forecasts. Discard that extra output. Use sealed parent
    # curves in its place so it cannot consume any post-revision curves.
    for start in range(0, len(tasks), len(ARMS)):
        part = tasks[start : start + len(ARMS)]
        mapping = {a: {"key": part[i % len(part)]} for i, a in enumerate(ARMS)}
        rows = issue.forecasts(
            brief, info | {"selected": mapping}, receipts, req, parent, parent
        )
        for k, a in zip(part, ARMS[: len(part)], strict=True):
            curves[k] = [rec["arms"][a] for rec in rows]
    return [
        {
            "design": ids.content_hash(sched),
            "arms": {label: curves[k][i] for label, k in order.items()},
        }
        for i, sched in enumerate(req)
    ]


def validate(brief, req, before, issued, selected):
    """All 12 slots, including fallbacks, must survive the same checks."""
    if not req:
        raise ValueError("Empty assignment")
    issue.schedule_only(brief, req)
    for q, ref, event in zip(req, before, issued, strict=True):
        if (
            ids.content_hash(q) != event["design"]
            or ref["design"] != event["design"]
            or set(event["arms"]) != set(LABELS)
        ):
            raise ValueError("Different requests or missing policies")
        seen = {}
        for name, val in event["arms"].items():
            rule, arm = name.split("/")
            key = selected[rule][arm]["key"]
            if val["selected"] != key or seen.setdefault(key, val) != val:
                raise ValueError("Deployment differs from the locked candidate")
            if rule == "original" and val != ref["arms"][arm]:
                raise ValueError("Original prediction changed")
            chk = issue.check_curve(
                q["initial"], len(q["time"]), brief.task.domains, val["predicted"]
            )
            if chk["issues"]:
                raise ValueError("Invalid forecast")


def one(args):
    study, out, key, brief, entry, decision, tag, verify, old_pin = args
    path = out / "issued" / key / "forecasts.json"
    with trials._lock(path.parent):
        req = ids.read(study.pilot / "requests" / (key + ".json"), entry["request"])[
            "schedules"
        ]
        if path.exists() and not verify:
            rec = trials.sealed_read(path)
            if (
                rec["key"] != key
                or rec["decision"] != decision[ids.DIGEST]
                or rec["plan"] != tag
                or rec["indices"] != entry["request_indices"]
            ):
                raise ValueError("Different forecast checkpoint")
        else:
            info, trials_by_key = issue.read_trials(
                study.folder / "fits" / key, decision["training"]
            )
            book = issue.source(study, "parent-issued", issue.PARENT_ISSUE, key, entry)
            if info["key"] != key or book["package"] != info["parent"]:
                raise ValueError("Wrong deployment parent")
            previous = book["predictions"]
            order = slice(None, None, -1 if verify else 1)
            if verify:
                direct = api.predict_public(
                    study.replay / "parents" / key, info["parent"], req[order]
                )
                if direct != previous[order]:
                    raise ValueError("Parent changed on reverse replay")
            values = predict(
                brief,
                info,
                trials_by_key,
                decision["selected"],
                req[order],
                previous[order],
            )[order]
            rec = locks.plain(
                {
                    "plan": tag,
                    "key": key,
                    "decision": decision[ids.DIGEST],
                    "indices": entry["request_indices"],
                    "forecasts": values,
                }
            )
        old = ids.read(study.folder / "issued" / key / "forecasts.json", old_pin)
        if old["decision"] != decision["training"] or old["indices"] != rec["indices"]:
            raise ValueError("Different historical forecast")
        validate(brief, req, old["forecasts"], rec["forecasts"], decision["selected"])
        if ids.DIGEST not in rec:
            rec = ids.write(path, rec)
        print("Checked", key, flush=True)
        return key, rec[ids.DIGEST]


def release(
    study: trials.Study, out: Path, choices: str, workers=1, verify=False
) -> str:
    if workers not in (1, 2, 3):
        raise ValueError("Use one to three workers")
    decisions = selection.decision_book(study, out, choices)
    index, briefs, _ = study.load()
    baseline = ids.read(study.folder / "issued/manifest.json", ORIGINAL)["tasks"]
    root = out / "issued"
    tag = ids.write(root / "plan.json", plan(choices))[ids.DIGEST]
    jobs = [
        (
            study,
            out,
            key,
            briefs[key.split("/")[0]],
            index["tasks"][key],
            decision,
            tag,
            verify,
            baseline[key],
        )
        for key, decision in sorted(decisions.items(), reverse=verify)
    ]
    with ProcessPoolExecutor(workers) as pool:
        results = dict(pool.map(one, jobs))
    return ids.write(root / "manifest.json", {"plan": tag, "tasks": results})[
        ids.DIGEST
    ]


if __name__ == "__main__":
    cli = trials.cli()
    cli.add_argument("out", type=Path)
    cli.add_argument("choices")
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    a = cli.parse_args()
    print(
        release(
            trials.Study(a.pilot, a.replay, a.folder),
            a.out,
            a.choices,
            a.workers,
            a.verify,
        )
    )
