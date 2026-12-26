"""Post-lock comparison of complete policy outputs and full-fit diagnostics."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean, median

import numpy as np

from scripts.efficient_assessment import pilot_check, transfer
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import read

from . import audit, behavior, issue, trials
from .issue import METHODS
from .nominate import POLICIES


def verify(study: trials.Study, training: str, issued: str) -> dict:
    """No training outcomes enter scoring until the full prediction ledger passes."""
    ledger = issue.frozen(study, training)
    root = study.folder / "issued"
    summary = ids.read(root / "manifest.json", issued)
    spec = ids.read(root / "plan.json", summary["plan"])
    if spec != {
        "source": ids.sha(Path(issue.__file__)),
        "training": training,
        "stage": issue.PILOT,
        "historical": issue.HISTORICAL,
        "parent": issue.PARENT_ISSUE,
        ids.DIGEST: summary["plan"],
    } or set(summary["tasks"]) != set(ledger["tasks"]):
        raise ValueError("Incomplete issue or changed comparison")
    assignments, briefs, _ = study.load()
    for key, pin in summary["tasks"].items():
        entry = assignments["tasks"][key]
        req = ids.read(study.pilot / "requests" / (key + ".json"), entry["request"])[
            "schedules"
        ]
        response = ids.read(root / key / "forecasts.json", pin)
        if (
            response["plan"] != summary["plan"]
            or response["key"] != key
            or response["decision"] != ledger["tasks"][key]
            or response["indices"] != entry["request_indices"]
            or len(response["forecasts"]) != len(req)
        ):
            raise ValueError("Wrong sealed assignment")
        brief = briefs[key.split("/")[0]]
        for q, record in zip(req, response["forecasts"], strict=True):
            if record["design"] != ids.content_hash(q) or set(record["arms"]) != set(
                METHODS
            ):
                raise ValueError("Unequal policy coverage")
            for v in record["arms"].values():
                check = pilot_check.check_curve(
                    q["initial"], len(q["time"]), brief.task.domains, v["predicted"]
                )
                if check["issues"]:
                    raise ValueError("Inadmissible curve")
    return summary


def events(rows, brief, entry, requests, forecasts):
    """Reproduce the raw scales independently of the optimization objective."""
    ends = entry["fit_indices"]
    names = brief.task.names("targets")
    scales = {k: float(np.std([rows[i]["targets"][k] for i in ends])) for k in names}
    result = []
    for i, q, p in zip(entry["request_indices"], requests, forecasts, strict=True):
        scores = {}
        for arm, pred in p["arms"].items():
            rec = pilot_check.inspect_event(
                rows[i], q, pred | {"status": "forecast"}, brief.task.domains, scales
            )
            if rec["issues"]:
                raise ValueError("Unrecorded issue")
            scores[arm] = {
                **{
                    k: pred[k]
                    for k in ("origin", "fallback", "scientific_eligible", "method")
                },
                "nmse": rec["nmse"],
                "targets": rec["targets"],
            }
        result.append({"event": i, "scores": scores})
    return result


def cost(folder: Path, trials_by_name: dict, roster: list[str]) -> dict:
    """Report the exact logical spending, including rejections and shared starts."""
    c = Counter()
    for k in roster:
        r = trials_by_name[k]
        result = r["result"]
        n = int(not result["issues"])
        generated = r["option"]["origin"] == "qwen"
        c.update(result["work"])
        c.update(
            {
                "slots": 1,
                "qualified": n,
                "qwen_slots": int(generated),
                "qwen_qualified": n * int(generated),
            }
        )
        c.update({"reason/" + s: 1 for s in result["issues"]})
        path = folder / "usage" / (k + ".json")
        if path.exists():
            receipt = trials.sealed_read(path)
            if receipt["trial"] != r[ids.DIGEST]:
                raise ValueError("Wrong cost binding")
            c["cpu"] += receipt["cpu"]
        else:
            c["unknown_time"] += 1
    return dict(c)


def aggregate(events: list) -> dict:
    out = {}
    for arm in METHODS:
        rows = [r["scores"][arm] for r in events]
        vals = [x["nmse"] for x in rows]
        out[arm] = {
            "n": len(vals),
            "nmse": fmean(vals),
            "worst": max(vals),
            "eligible": sum(x["scientific_eligible"] for x in rows),
            "fallbacks": sum(x["fallback"] for x in rows),
            "routes": dict(Counter(x["origin"] for x in rows)),
        }
    return out


def stats(records: dict, families: dict[str, str]) -> dict:
    """Equal system means. Family membership is supplied by the reporter only."""
    result = {}
    for cohort in ("A", "B", "omitted", "full"):
        which = ("A", "B") if cohort == "omitted" else (cohort,)
        metrics = {}
        for arm in METHODS:
            per = {
                k: fmean(v[fold][arm]["nmse"] for fold in which)
                for k, v in records.items()
            }
            groups = defaultdict(list)
            for k, v in per.items():
                groups[families.get(k, k)].append(v)
            panels = [v[fold][arm] for v in records.values() for fold in which]
            metrics[arm] = {
                "systems": per,
                "mean": fmean(per.values()),
                "median": median(per.values()),
                "mean_by_group": fmean(fmean(g) for g in groups.values()),
                "groups": len(groups),
                "worst_event": max(v["worst"] for v in panels),
                **{
                    s: sum(v[s] for v in panels) for s in ("n", "eligible", "fallbacks")
                },
            }
        for left, right in (("D", "F"), ("H", "D"), ("H", "F"), ("H", "original")):
            changes = {
                k: v - metrics[right]["systems"][k]
                for k, v in metrics[left]["systems"].items()
            }
            leave_one = [
                fmean(n for j, n in changes.items() if k != j) for k in changes
            ]
            metrics[left + "-" + right] = {
                "delta": fmean(changes.values()),
                "systems": changes,
                "lower": sum(v < -1.0e-12 for v in changes.values()),
                "ties": sum(abs(v) <= 1.0e-12 for v in changes.values()),
                "higher": sum(v > 1.0e-12 for v in changes.values()),
                "leave_one_system": [min(leave_one), max(leave_one)],
            }
        result[cohort] = metrics
    return result


def score(study: trials.Study, training: str, issued: str, groups: dict[str, str]):
    seals = verify(study, training, issued)
    ledger = issue.frozen(study, training)
    panel = ids.read(study.replay / "edges.json", audit.PARENT_SIGNS)
    evidence = ids.read(study.folder / "proposals.json", ledger["offers"])
    index, briefs, _ = study.load()
    # First read of evaluation answers. Only sealed public training data.
    registry = read(study.pilot / "intake.json", index["intake"])["packets"]
    systems = {}
    costs = {arm: Counter() for arm in (*POLICIES, "distinct")}
    for code, brief in sorted(briefs.items()):
        token = index["tasks"][code + "/full"]["intake"]
        record = registry[token]
        name = record["system"]
        t, rows = transfer.packet(study.pilot / "intake", token, record["files"])
        if t != brief.task or name in systems:
            raise ValueError("Changed task or overlap")
        overall = {}
        for fold in ("A", "B", "full"):
            key = f"{code}/{fold}"
            entry = index["tasks"][key]
            positions = pilot_check._positions(len(rows), fold)
            if positions != (entry["fit_indices"], entry["request_indices"]):
                raise ValueError("Wrong training assignment")
            directory = study.folder / "fits" / key
            info, traces = issue.read_trials(directory, ledger["tasks"][key])
            req = ids.read(
                study.pilot / "requests" / (key + ".json"), entry["request"]
            )["schedules"]
            batch = ids.read(
                study.folder / "issued" / key / "forecasts.json", seals["tasks"][key]
            )
            evaluation = events(rows, brief, entry, req, batch["forecasts"])
            comp = aggregate(evaluation)
            dollars = {
                k: cost(directory, traces, v)
                for k, v in (info["rosters"] | {"distinct": list(traces)}).items()
            }
            for k, v in dollars.items():
                costs[k].update(v)
            analyses = audit.assess(
                brief, info, traces, evidence["claims"][code], panel["tasks"].get(key)
            )
            result = {
                "training": info[ids.DIGEST],
                "issued": batch[ids.DIGEST],
                "events": evaluation,
                "scores": comp,
                "cost": dollars,
                "reviews": analyses,
                "selected": info["selected"],
            }
            if fold == "full":
                for k in POLICIES:
                    if comp[k]["fallbacks"] or not isclose(
                        comp[k]["nmse"],
                        info["selected"][k]["loss"],
                        rel_tol=1e-8,
                        abs_tol=1e-10,
                    ):
                        raise ValueError(
                            f"Full fit and released forecast disagree for {key}/{k}"
                        )
                result["features"] = behavior.inspect(brief, rows, batch["forecasts"])
            analysis = ids.write(
                study.folder / "scores" / (key + ".json"), locks.plain(result)
            )
            overall[fold] = {**comp, "details": analysis[ids.DIGEST]}
        systems[name] = overall | {"code": code}
    if not set(groups) <= set(systems):
        raise ValueError("Unregistered reporting group")
    config = {
        "files": {
            Path(p).name: ids.sha(Path(p))
            for p in (__file__, issue.__file__, audit.__file__, behavior.__file__)
        },
        "issued": issued,
        "training": training,
        "groups": groups,
        "parent_audit": audit.PARENT_SIGNS,
    }
    summary = ids.write(
        study.folder / "scores.json",
        locks.plain(
            {
                "protocol": config,
                "systems": systems,
                "policy_cost": costs,
                "summary": stats(systems, groups),
            }
        ),
    )
    return summary


if __name__ == "__main__":
    parser = trials.cli()
    parser.add_argument("training")
    parser.add_argument("issued")
    parser.add_argument(
        "--groups", default="{}", help="Evaluation-only system to group map"
    )
    a = parser.parse_args()
    result = score(
        trials.Study(a.pilot, a.replay, a.folder),
        a.training,
        a.issued,
        json.loads(a.groups),
    )
    print(
        json.dumps(
            {
                k: v["mean"]
                for k, v in result["summary"]["omitted"].items()
                if k in METHODS
            }
        )
    )
    print(result[ids.DIGEST])
