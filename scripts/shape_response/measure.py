"""Post-lock scoring of full fits, omitted events, and joint omissions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import evaluate
from scripts.forecast_all import batch, issue, paired_score, score
from scripts.graph_release import locks, release

from . import landmarks, study

ARMS = ("selected", "allow_losses", "parallel", "coupled", "no_activation", "no_turns")
PARTS = (0.01, 0.02, 0.05)


def load(folder):
    r = sealed_read(folder / "record.json")
    if "export" not in r:
        return r, {}
    return sealed_read(folder / "fit/export.json"), sealed_read(
        folder / "predictions.json"
    )["value"]


def curves(row, scales, attempt, pulse):
    pred = attempt["predicted"]
    item = score.error(row, attempt, scales)
    if pulse:
        item["shapes"] = {
            str(frac): {
                k: landmarks.compare(
                    row["time"],
                    obs,
                    pred[k],
                    scales[k],
                    onset=pulse["onset"],
                    part=frac,
                )
                for k, obs in row["targets"].items()
            }
            for frac in PARTS
        }
    return item


def compare(row, scales, old, trials, pulse):
    fallback = old["attempts"][old["method"]]
    stats = {"prior": curves(row, scales, fallback, pulse)}
    used = []
    failed = []
    for arm in ARMS:
        item = trials.get(arm)
        if item and item["status"] == "forecast":
            stats[arm] = curves(row, scales, item, pulse)
            used.append(arm)
        else:
            stats[arm] = stats["prior"]
            if item:
                failed.append(arm)
    return {
        "scores": stats,
        "used": used,
        "failed": failed,
        "previous": old["method"],
        "changed": "selected" in used,
    }


def summary(records, *, peaks=True):
    table = evaluate.aggregate(records)
    for arm, entry in table.items():
        entry["issued"] = (
            sum(arm in row["used"] for row in records)
            if arm != "prior"
            else len(records)
        )
        entry["warnings"] = sum(
            bool(row["scores"][arm].get("warnings")) for row in records
        )
        entry["failed"] = sum(arm in row["failed"] for row in records)
        entry["peaks"] = {}
        for frac in PARTS if peaks else ():
            groups = [
                q["scores"][arm]["shapes"][str(frac)]
                for q in records
                if "shapes" in q["scores"][arm]
            ]
            if not groups:
                continue
            out = entry["peaks"][str(frac)] = {}
            for k in groups[0]:
                series = [block[k] for block in groups if block[k]["informative"]]
                if not series:
                    continue
                matches = [v for v in series if v["count_ok"]]
                shifts = [abs(t) for v in matches for t in v["ordered_shifts"]]
                nums = [len(v["predicted"]) - len(v["observed"]) for v in series]
                out[k] = {
                    "events": len(series),
                    "counts_match": len(matches),
                    "too_many": sum(x > 0 for x in nums),
                    "too_few": sum(x < 0 for x in nums),
                    "count_and_timing": sum(not v["error"] for v in series),
                    "dominant_mae": fmean(abs(v["dominant_error"]) for v in series),
                    "dominant_height_mae": fmean(
                        abs(v["dominant_height_error"]) for v in series
                    ),
                    "ordered_mae_given_count": fmean(shifts) if shifts else None,
                }
    return table


def _old(prior, key, rows, omit):
    if omit:
        old = sealed_read(prior / "forecasts" / key / "predictions.json")["value"]
        return dict(zip(sorted(omit), old["forecasts"], strict=True))
    c = issue.context(prior / "numerical3" / key, prior / "base" / key)
    return {r["trajectory_id"]: issue.forecast(c, inputs(r)) for r in rows}


def _fit(export):
    best = export.get("alternatives", {}).get("selected")
    trials = export.get("trials", {})
    return {
        "status": export["status"],
        "reason": export.get("reason"),
        "detail": export.get("detail"),
        "choice": best,
        "alternatives": export.get("alternatives"),
        "before": export.get("prior"),
        "after": trials[best]["metrics"] if best else None,
        "max_change": trials[best]["review"]["max_change_sd"] if best else None,
        "repeated": export.get("repeated"),
        "trials": len(trials),
        "eligible": sum(
            "review" in v and not v["review"]["reasons"] for v in trials.values()
        ),
        "blocks": dict(
            Counter(
                code
                for v in trials.values()
                for code in (
                    v["review"]["reasons"]
                    if "review" in v
                    else ["numerical_or_inactive"]
                )
            )
        ),
    }


def _fold(records, prior, root, rows, name, fold, meta, evidence):
    key = name + "/" + fold
    export, changes = load(root / key)
    ids = meta["omit"]
    original = _old(prior, key, rows, ids)
    scales = score._scales([r for r in rows if r["trajectory_id"] not in ids])
    for row in rows:
        event = row["trajectory_id"]
        if event not in original:
            continue
        predictions = {k: v[event] for k, v in changes.items()}
        if original[event]["design"] != content_hash(inputs(row)):
            raise ValueError("Old and new requests differ")
        entry = compare(row, scales, original[event], predictions, evidence.get(event))
        records.append({"packet": name, "event": event, "fold": fold, **entry})
    return _fit(export)


def _paired(prior, root, rows, case, key):
    packet = case["packet"]
    old = sealed_read(prior / "paired" / key / "predictions.json")
    frames = []
    for cond, fold in (("omitted", key), ("included", "full")):
        source = old[cond]
        raw = source["forecasts"]
        ex, offers = load(root / packet / fold)
        labels = [case["event"], "input_reset", *sorted(case["controls"])]
        selected = offers.get("selected", {})
        revised = []
        for name, forecast in zip(labels, raw, strict=True):
            replacement = selected.get(name)
            if name == "input_reset" and cond == "included" and selected:
                # Only use a previously sealed prediction if the design is identical.
                matches = [
                    label
                    for label, c in zip(labels, raw, strict=True)
                    if label != "input_reset" and c["design"] == forecast["design"]
                ]
                if matches:
                    replacement = selected[matches[0]]
                else:
                    raise ValueError("Supplementary reset needs a matching design")
            if replacement and replacement["status"] == "forecast":
                forecast = forecast | {
                    "method": "revised",
                    "attempts": {"revised": replacement},
                }
            revised.append(forecast)
        for label, run in (("prior", source), ("selected", {"forecasts": revised})):
            for report in paired_score.assess(case, rows, run, cond):
                frames.append({"version": label, "repair": ex["status"], **report})
    return frames


def run(out, root, prior, paths):
    lock = study.verify(root, prior, paths)
    prior_lock = batch.verify(
        prior / "forecasts", prior / "base", prior / "numerical3", paths
    )
    config = sealed_read(root / "plan.json")["config"]
    with _lock(out):
        method = {
            "study": study.identity(),
            "score": content_hash(Path(__file__).read_text()),
            "metrics": content_hash(Path(evaluate.__file__).read_text()),
            "paired_metrics": content_hash(Path(paired_score.__file__).read_text()),
        }
        pin = locks.pin(
            out,
            {
                "predictions": lock["artifact_sha256"],
                "previous": prior_lock["artifact_sha256"],
            },
            method,
        )
        decisions = {}
        held = []
        in_sample = []
        summary_by = {}
        paired = []
        for p in sorted(paths):
            _, rows = release.packet(p)
            support = landmarks.support(rows)
            evidence = support[0]["events"] if len(support) == 1 else {}
            folds = []
            train = []
            for fold, meta in config["cases"][p.name].items():
                if not evidence and not meta["omit"]:
                    continue
                results = folds if meta["omit"] else train
                detail = _fold(results, prior, root, rows, p.name, fold, meta, evidence)
                if evidence:
                    decisions[p.name + "/" + fold] = detail
            if sorted(r["event"] for r in folds) != sorted(
                r["trajectory_id"] for r in rows
            ):
                raise ValueError("Lost event")
            if evidence:
                summary_by[p.name] = {
                    "held": summary(folds),
                    "training": summary(train),
                }
                for key, case in config["pairs"].items():
                    if case["packet"] == p.name:
                        export, _ = load(root / p.name / key)
                        decisions[p.name + "/" + key] = _fit(export)
                        paired.extend(_paired(prior, root, rows, case, key))
            held.extend(folds)
            in_sample.extend(train)
        if len(held) != prior_lock["requested"]:
            raise ValueError("Lost request")
        result = {
            "plan": pin,
            "decisions": decisions,
            "events": held,
            "full_events": in_sample,
            "supplement": paired,
            "overall": summary(held, peaks=False),
            "by_packet": summary_by,
            "pulse": summary(
                [v for v in held if v["packet"] in summary_by], peaks=False
            ),
        }
        return sealed_write(out / "scores.json", locks.plain(result))


if __name__ == "__main__":
    p = study.parser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(run(a.out, a.root, a.prior, a.paths)["artifact_sha256"])
