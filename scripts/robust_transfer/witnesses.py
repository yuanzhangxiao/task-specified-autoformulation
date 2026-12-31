"""Inspect exact forced-history witnesses from public training, without refitting."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import fit
from scripts.flow_verifier import engine
from scripts.formal_evaluation import identity as ids
from scripts.protected_functions import diagnosis, enrollment
from scripts.protected_functions import issue as previous

from . import models, preflight, report


def replay(t, point):
    """Recover the fitted curves and check the sealed loss on the original mesh."""
    result = point["result"]
    function = point["addition"]
    field = models.build(t.brief, point["model"], function)
    theta = models.allowed(t, field, result["theta"], function is not None)
    x, status = fit.check(field, t.data.mesh, theta)
    if result["issues"] or status["issues"]:
        raise ValueError("Expected a qualified training fit")
    return engine.checked_values(t, result, x)


def trace(t, item, before, after) -> dict:
    """Stop the plot as soon as another input or the sampling clock changes."""
    first = item["largest"]
    a, b = first["low_index"], first["high_index"]
    keys = t.brief.keys
    source = keys[item["source"]]
    y = item["target"]
    target = keys[y]
    output = t.brief.y.index(y)
    pair = [t.rows[a], t.rows[b]]
    supplies = [r["inputs"] | r["auxiliaries"] for r in pair]
    if (
        a == b
        or pair[0]["covariates"] != pair[1]["covariates"]
        or any(
            pair[0]["targets"][keys[v]][0] != pair[1]["targets"][keys[v]][0]
            for v in t.brief.y
        )
    ):
        raise ValueError("Incompatible starts")
    end = 0
    for j, (ta, tb) in enumerate(zip(*(r["time"] for r in pair), strict=False)):
        if ta != tb or any(
            name != source and supplies[0][name][j] != supplies[1][name][j]
            for name in (keys[s] for s in t.brief.u)
            if name in supplies[0]
        ):
            break
        end = j + 1
    k = first["sample"]
    driver = [list(v[source][:end]) for v in supplies]
    if k <= 0 or k >= end or driver[0][: k + 1] == driver[1][: k + 1]:
        raise ValueError("No isolated input contrast")
    actual = [r["targets"][target][k] for r in pair]
    if actual != [first["low"], first["high"]] or pair[0]["time"][k] != first["time"]:
        raise ValueError("Different observed witness")
    common = before[a, output, :end]
    gap = max(abs(common - before[b, output, :end]))
    scale = t.data.info["sd"][target]
    if not (math.isfinite(gap) and gap <= 1e-8 * scale):
        raise ValueError("Numerical replay disagrees on a matched prefix")
    return {
        "source": item["source"],
        "target": y,
        "source_name": source,
        "target_name": target,
        "events": [r["trajectory_id"] for r in pair],
        "clock": pair[0]["time"][:end],
        "sample": k,
        "driver": driver,
        "truth": [r["targets"][target][:end] for r in pair],
        "common": common.tolist(),
        "common_gap_sd": float(gap / scale),
        "after": None
        if after is None
        else [after[i, output, :end].tolist() for i in (a, b)],
        "sd": scale,
        "conditional_bound": item["bound"],
    }


def extract(t, old, new) -> list[dict]:
    """At most one illustration per source-output pair, largest standardized gap."""
    if old is None or "readout" in old:
        return []
    pre = preflight.history(t, old["model"])
    active = [p for p in pre["conditional"] if p["bound"] > 1e-11]
    if not active:
        return []
    before = replay(t, old)
    after = None if new is None or "readout" in new else replay(t, new)
    graph = models.restore(t.brief, old["model"])
    rows = []
    for item in active:
        example = trace(t, item, before, after)
        scope = diagnosis.ancestors(graph.edges, item["target"])
        rows.append(
            example
            | {
                "bound": pre["bound"],
                "loss": old["result"]["loss"],
                "accessible": [u for u in t.brief.u if u in scope],
                "after_loss": None if after is None else new["result"]["loss"],
                "equations": models.equations(t.brief, old),
                "after_equations": []
                if after is None
                else models.equations(t.brief, new),
            }
        )
    return rows


def load(name, panel, reference, protected, pin):
    """Read the two training locks and no new input schedules or forecast outcomes."""
    from scripts.independent_verifier import training

    prior, original, jobs = previous.load_lock(panel, reference, protected, pin)
    rows = []
    checked = 0
    for job in jobs:
        if job.rep is None:
            continue
        _, lib, _ = enrollment.original(job, original["jobs"][job.name])
        arm = f"routed.s{job.rep}"
        dest = protected / "fits" / job.name
        saved = prior["jobs"][job.name]
        model = p.load(dest / "models/routed.json", saved["models"][arm])
        item = p.load(dest / "result.json", saved["extension"]["result"])
        if (
            model["arm"] != arm
            or model["inputs"] != job.commitment
            or model["result"] != saved["extension"]["result"]
            or item["library"] != lib[ids.DIGEST]
            or model["selected"] != item["decisions"]["routed"]["selected"]
        ):
            raise ValueError("Inconsistent training decisions")
        t = training.receive(job.packet)
        rows.extend(
            r | {"id": job.name} for r in extract(t, lib["selected"], model["selected"])
        )
        checked += 1
    return {
        "panel": name,
        "training": pin,
        "jobs": checked,
        "rows": sorted(rows, key=lambda x: (x["id"], x["source"], x["target"])),
    }


def render(panels: list[dict]) -> str:
    if not panels or len({v["panel"] for v in panels}) != len(panels):
        raise ValueError("Expected distinct panels")
    if not any(row["rows"] for row in panels):
        raise ValueError("No single-input witnesses")
    template = Path(__file__).with_name("witnesses.html").read_text()
    key = "@@MATCHES@@"
    if template.count(key) != 1:
        raise ValueError("Missing template marker")
    raw = json.dumps(
        panels,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return template.replace(
        key, raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--study",
        nargs=5,
        action="append",
        required=True,
        metavar=("TITLE", "PANEL", "REFERENCE", "PROTECTED", "PIN"),
    )
    a = parser.parse_args()
    panels = [
        load(name, Path(panel), Path(reference), Path(protected), pin)
        for name, panel, reference, protected, pin in a.study
    ]
    report.publish(a.dest, render(panels))
    print(
        json.dumps(
            {"sha256": ids.sha(a.dest), "pairs": [len(k["rows"]) for k in panels]}
        )
    )


if __name__ == "__main__":
    main()
