"""Score every verified forecast and retain a paired record of any fallback."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study as batches
from scripts.forecast_all import score
from scripts.graph_panel.freeze import _independent
from scripts.graph_release import locks, release
from scripts.shape_response import landmarks, measure

from . import study

ARMS = ("prior", "panel", "challenger", "selected", "strict")
SMALL = ("direct", "coupled", "routed", "unshaped", "loss_only")


def _read(folder, binding):
    raw = sealed_read(folder / "curves.json")
    if raw["plan"] != binding:
        raise ValueError("Mismatched forecast binding")
    return raw["value"]


def verify(root, base, compact, paths):
    fits = study.verify(root, base, compact, paths)
    closed = sealed_read(compact / "decisions.json")
    a = sealed_read(root / "issued/forecasts.json")
    b = sealed_read(compact / "forecasts/issued.json")
    if (
        a["choices"] != fits["artifact_sha256"]
        or b["fits"] != closed["artifact_sha256"]
    ):
        raise ValueError("Unverified parent data")
    first, second = {}, {}
    for label, _, _, requests in batches.jobs(paths):
        parent = content_hash([a["choices"], label, requests])
        smaller = content_hash([b["fits"], label, requests])
        records = _read(root / "issued" / label, parent)
        alternatives = _read(compact / "forecasts" / label, smaller)
        if set(records) != set(requests) or any(
            records[k]["design"] != content_hash(e) for k, e in requests.items()
        ):
            raise ValueError("Different or missing requests")
        if any(set(item) != set(requests) for item in alternatives.values() if item):
            raise ValueError("Incomplete compact forecast batch")
        first[label] = content_hash([parent, records])
        second[label] = content_hash([smaller, alternatives])
    if a["records"] != first or b["issued"] != second:
        raise ValueError("Changed issued trajectories")
    return {"joint": a["artifact_sha256"], "compact": b["artifact_sha256"]}


def event(row, old, options, scales, pulse):
    main = old["methods"]
    label = row["trajectory_id"]
    attempts = old["attempts"]
    errors = {}
    used = []
    fallback = []
    # Preserve the prior and compare against exactly the same rows.
    for k in ARMS:
        chosen = attempts[main[k]]
        if chosen["status"] != "forecast":
            raise ValueError("No final forecast")
        if k in ("prior", "panel") or main[k] != main["panel"]:
            used.append(k)
        if old["failed"] and k == "challenger":
            fallback.append(k)
        errors[k] = measure.curves(row, scales, chosen, pulse)
    if options:
        for k in SMALL:
            option = options[k].get(label)
            if option and option["status"] == "forecast":
                used.append(k)
            else:
                if option:
                    fallback.append(k)
                option = attempts[main["panel"]]
            errors[k] = measure.curves(row, scales, option, pulse)
        if (
            main["challenger"] == "compact"
            and attempts["compact"]["predicted"]
            != options["protected"][label]["predicted"]
        ):
            raise ValueError("Standalone and combined rollouts disagree")
    return {
        "event": label,
        "scores": errors,
        "used": used,
        "failed": fallback,
        "methods": main,
        "unsupported_changes": old["unsupported_input_changes"],
        "parent_fallback": old["parent_fallback"],
    }


def summary(events, *, peaks=True):
    # Different prompts can have different targets and applicability.
    shared = [{**e, "scores": {k: e["scores"][k] for k in ARMS}} for e in events]
    values = measure.summary(shared, peaks=peaks)
    additional = [e for e in events if "direct" in e["scores"]]
    if additional:
        smaller = measure.summary(additional, peaks=peaks)
        values.update({k: smaller[k] for k in SMALL})
    if events:
        base = "panel"
        for k, item in values.items():
            item["distinct_from_panel"] = sum(
                k in e["scores"]
                and k in e["methods"]
                and e["methods"][k] != e["methods"]["panel"]
                for e in events
            )
            item["own_fit_used"] = item.pop("issued")
            item["issued"] = sum(
                k in e["scores"] and e["scores"][k]["status"] == "forecast"
                for e in events
            )
            paired = [
                e["scores"][k]["nmse"] - e["scores"][base]["nmse"]
                for e in events
                if k in e["scores"]
                and e["scores"][k]["nmse"] is not None
                and e["scores"][base]["nmse"] is not None
            ]
            item["vs_panel"] = {
                "win": sum(a < -1.0e-10 for a in paired),
                "loss": sum(a > 1.0e-10 for a in paired),
                "paired": len(paired),
            }
    return {
        "n": len(events),
        "metrics": values,
        "methods": {k: dict(Counter(e["methods"][k] for e in events)) for k in ARMS},
        "unsupported": sum(bool(e["unsupported_changes"]) for e in events),
        "fallback": sum(
            bool(e["parent_fallback"] or "challenger" in e["failed"]) for e in events
        ),
    }


def gather(root, base, compact, paths):
    ledger, full = [], []
    sizes = {}
    for path in sorted(paths):
        _, data = release.packet(path)
        labels = {row["trajectory_id"]: row for row in data}
        support = landmarks.support(data)
        schedules = support[0]["events"] if len(support) == 1 else {}
        items = []
        for part in sorted(study.parents.manifest([path])[path.name]):
            subset = path.name + "/" + part
            scales = sealed_read(base / subset / "decision.json")["scales"]
            predictions = sealed_read(root / "issued" / subset / "curves.json")["value"]
            alternate = sealed_read(compact / "forecasts" / subset / "curves.json")[
                "value"
            ]
            for k, record in sorted(predictions.items()):
                r = event(labels[k], record, alternate, scales, schedules.get(k))
                (full if part == "full" else items).append(
                    {"packet": path.name, "fold": part, **r}
                )
        if len(items) != len(labels) or {e["event"] for e in items} != set(labels):
            raise ValueError("Bad event coverage")
        sizes[path.name] = summary(items)
        ledger.extend(items)
    unknown = [r for r in ledger if r["methods"]["prior"] not in score.GRAPH]
    active = [r for r in ledger if r["methods"]["selected"] != r["methods"]["prior"]]
    extra = [r for r in ledger if "routed" in r["scores"]]
    avg = {}
    for label in ARMS:
        if all(info["metrics"][label]["valid"] == info["n"] for info in sizes.values()):
            avg[label] = fmean(
                info["metrics"][label]["mean"] for info in sizes.values()
            )
    return {
        "events": ledger,
        "full": full,
        "packets": sizes,
        "overall": summary(ledger, peaks=False),
        "previously_missing": summary(unknown, peaks=False),
        "changed": summary(active, peaks=False),
        "pulse": summary(extra, peaks=False),
        "equal_packet_mean": avg,
    }


def run(root, base, compact, paths, out):
    for other in (root, base, compact):
        _independent(out, other, paths)
    lock = verify(root, base, compact, paths)
    with _lock(out):
        code = {
            "policy": study.identity(),
            "scorer": content_hash(Path(__file__).read_text()),
            "shared": content_hash(Path(measure.__file__).read_text()),
        }
        key = locks.pin(out, lock, code)
        results = gather(root, base, compact, paths)
        return sealed_write(out / "scores.json", locks.plain({"plan": key, **results}))


if __name__ == "__main__":
    p = study.parser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = run(a.root, a.base, a.compact, a.paths, a.out)
    print(report["artifact_sha256"], report["overall"]["metrics"]["selected"])
