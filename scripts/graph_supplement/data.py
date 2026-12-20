"""Bind graph studies, replay all displayed errors and keep both omissions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from statistics import fmean

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all.score import _scales
from scripts.graph_release import release
from scripts.graph_report.dataset import independent, same

from . import regret


def verify(row, curve, sd, expected):
    """Check the series associated with each label, including its start."""
    target = row["targets"]
    if target.keys() != curve.keys() or set(sd) != set(target):
        raise ValueError("Channel labels changed")
    losses = []
    for k, y in curve.items():
        same(y[0], target[k][0])
        losses.append(independent(target[k], y, sd[k]))
    same(fmean(losses), expected)


def table(rows):
    lookup = {}
    for row in rows:
        key = (row["packet"], row["event"])
        if key in lookup:
            raise ValueError("Repeated event")
        lookup[key] = row
    return lookup


class Panel:
    """Read either the event or the command study, always after scoring."""

    def __init__(self, root: Path, experiment: Path, grouped: bool):
        self.grouped = grouped
        self.curves = root / ("schedule-scored" if grouped else "joint/issued")
        self.original = sealed_read(
            root / ("schedule-scored" if grouped else "joint-results") / "scores.json"
        )
        self.pred = sealed_read(experiment / "predictions.json")
        self.decision = sealed_read(experiment / "decisions.json")
        self.score = sealed_read(experiment / "scores.json")
        if (
            self.pred["decisions"] != self.decision["artifact_sha256"]
            or self.score["predictions"] != self.pred["artifact_sha256"]
        ):
            raise ValueError("The command selector binding changed")
        self.index = table(self.original["events"])
        self.changes = {}
        if grouped:
            segments = sealed_read(root / "plateau-review/scores.json")
            self.changes = table(segments["events"])
            if self.index.keys() != self.changes.keys():
                raise ValueError("Changed supplement denominator")
        self.digests = {
            "models": self.decision["artifact_sha256"],
            "predictions": self.pred["artifact_sha256"],
            "nested": self.score["artifact_sha256"],
            "original": self.original["artifact_sha256"],
        }
        if grouped:
            self.digests["supplement"] = segments["artifact_sha256"]

    def details(self, name, fold, eid, row, scale, before):
        """Projection of independently locked v3 and v4 forecasts."""
        tag = name + "/" + fold
        if self.grouped:
            record = self.pred["records"][tag][eid]
            model = self.decision["records"][tag]
            data = record["values"]
        else:
            record = self.pred["records"][name][eid]
            model = self.decision["records"][name][fold]
            if record["fold"] != fold:
                raise ValueError("Different outer omission")
            data = record["arms"]
        if record["request"] != content_hash(inputs(row)):
            raise ValueError("Changed query")
        metric = self.score["cases"][name]["events"][eid]["nmse"]
        arms = {}
        for k in ("v3", "v4"):
            curve = data[k]["predicted"]
            verify(row, curve, scale, metric[k])
            arms[k] = curve
        for k in ("risk", "nested"):
            same(metric[k], metric[model["choices"][k]])
        same(metric["risk"], before)
        return {
            "candidates": arms,
            "distance": regret.distance(arms["v3"], arms["v4"], scale),
            "choices": model["choices"],
            "inner": model["selection"]["scores"],
            "flips": model["selection"]["flips"],
            "groups": len(model["groups"]),
            "nmse": metric,
        }

    def packet(self, name, rows):
        withheld = {}
        for eid in rows:
            fold = self.index[name, eid]["fold"]
            withheld.setdefault(fold, set()).add(eid)
        views = {}
        for fold, keys in withheld.items():
            sd = _scales([row for i, row in rows.items() if i not in keys])
            source = sealed_read(
                self.curves
                / name
                / fold
                / ("forecasts.json" if self.grouped else "curves.json")
            )["value"]
            if set(source) != keys:
                raise ValueError("Incomplete predictions")
            for eid in sorted(keys):
                row = rows[eid]
                info = self.index[name, eid]
                parsed = source[eid]
                key = parsed["methods"]["selected"]
                raw = parsed["attempts"][key]["predicted"]
                original = info["scores"]["selected"]["nmse"]
                verify(row, raw, sd, original)
                v = {
                    "fold": fold,
                    "default": raw,
                    "original": original,
                    "method": key,
                    "after": original,
                    "after_method": key,
                    "final": original,
                }
                if self.grouped:
                    delta = self.changes[name, eid]
                    same(delta["before"]["nmse"], original)
                    v.update(after=delta["after"]["nmse"], after_method=delta["method"])
                if name in self.score["cases"]:
                    d = self.details(name, fold, eid, row, sd, v["after"])
                    v.update(d, final=d["nmse"]["nested"])
                else:
                    same(v["after"], original)
                views[eid] = v
        return views


def traces(root, out):
    """Extract contributions only where the graph is actually supported."""
    source = root / "effects"
    digest = sealed_read(source / "decomposed.json")
    audit = sealed_read(source / "audit.json")
    if digest["artifact_sha256"] != audit["source"]:
        raise ValueError("Decomposition changed")

    @lru_cache(maxsize=4)
    def get(tag):
        d = sealed_read(source / tag / "effects.json")["value"]
        if digest["ledger"][tag] != content_hash(d):
            raise ValueError("Changed decomposition")
        return d

    for example in audit["events"]:
        name, fold, eid = (example[k] for k in ("packet", "fold", "event"))
        if name not in out:
            continue
        record = out[name][eid]
        label = "full" if fold == "full" else "omitted"
        if label in record or (label == "omitted" and record["event"]["fold"] != fold):
            raise ValueError("Unmatched path audit")
        info = get(name + "/" + fold)
        event = info["events"][eid]
        target = info["targets"][1]
        peaks = {}
        for k, y in event["curves"].items():
            s = example["scores"][k]
            verify(record["row"], y, info["scales"], s["nmse"])
            p = s.get("shapes", {}).get("0.02", {}).get(target)
            if p and p["informative"]:
                peaks[k] = p["predicted"]
                peaks["observed"] = p["observed"]
        record[label] = {
            "target": target,
            "series": {k: q[target] for k, q in event["curves"].items()},
            "parts": event["parts"],
            "peaks": peaks,
            "ports": [q["name"] for q in info["inputs"]],
            "chosen": event["selected"],
            "loss": {k: s["per_target"][target] for k, s in example["scores"].items()},
        }
    return {
        "receipt": audit["artifact_sha256"],
        "max_gap": audit["max_gap"],
        "sum_error": audit["max_error"],
    }


def load(root, earlier, grouped, public):
    a = Panel(root, earlier, False)
    b = Panel(root, grouped, True)
    if a.score["cases"].keys() != b.score["cases"].keys():
        raise ValueError("Different command-study cases")
    by = {}
    for name in sorted(b.original["packets"]):
        path = public / name
        if path.resolve().parent != public.resolve():
            raise ValueError("Invalid packet location")
        _, events = release.packet(path)
        rows = {e["trajectory_id"]: e for e in events}
        x = a.packet(name, rows)
        y = b.packet(name, rows)
        by[name] = {
            k: {"row": row, "event": x[k], "command": y[k]} for k, row in rows.items()
        }
    if len(b.index) != sum(map(len, by.values())):
        raise ValueError("Missing packet")
    attribution = traces(root, by)
    speed = sealed_read(root / "speed-scored/scores.json")
    return {
        "by": by,
        "limits": {
            name: {
                scope: regret.audit({i: v[scope] for i, v in by[name].items()})
                for scope in ("event", "command")
            }
            for name in a.score["cases"]
        },
        "original": a.digests,
        "grouped": b.digests,
        "effects": attribution,
        "devices": sorted(a.score["cases"]),
        "clock": speed["summaries"],
        "timing": speed["artifact_sha256"],
    }
