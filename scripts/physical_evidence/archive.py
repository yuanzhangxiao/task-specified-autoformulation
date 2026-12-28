"""Adapt sealed discovery decisions. Planning has no sensor data argument."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import (
    channels,
    explain,
    forecast,
    probe_readings,
    probes,
    sensors,
)
from scripts.verification_feedback.revise import record

from . import protocol, sampling
from .geometry import Panel, Space

PARTS = {"primary": integrate.FINE, "refined": integrate.FINE * 2}
SIGNATURE = ("citation", "kind", "role", "source", "target", "actor")


def files() -> dict:
    dependencies = [
        __file__,
        sampling.__file__,
        probes.__file__,
        probe_readings.__file__,
    ]
    return protocol.code() | {
        "adapter": {Path(p).name: ids.sha(Path(p)) for p in dependencies}
    }


def public_proxy(rows: list[dict]) -> np.ndarray:
    """All current observed signals and elapsed time in a single linear rival."""

    def signals(r):
        return r["inputs"] | r["auxiliaries"] | r["covariates"] | r["targets"]

    keys = sorted(signals(rows[0]))
    result = []
    for r in rows:
        t = np.asarray(r["time"], float)
        v = signals(r)
        if sorted(v) != keys:
            raise ValueError("Public channels changed")
        columns = [np.broadcast_to(np.asarray(v[k], float), t.shape) for k in keys]
        result.append(np.column_stack([t - t[0], *columns]))
    return np.vstack(result)


def _roles(entry: dict) -> list[dict]:
    return [
        {k: c[k] for k in SIGNATURE}
        for f in entry["findings"]
        if (
            (c := f["claim"]).get("actor") == "internal"
            and c["role"] == "required"
            and c["status"] == "consistent"
        )
    ]


def nominate(reports: dict, primary: str) -> dict:
    """Never choose the best physical match or use an optional sketch as a label."""
    if (
        len({ids.content_hash([r["reading"], r["limits"]]) for r in reports.values()})
        != 1
    ):
        raise ValueError("Need agreement about the mathematical requirement")
    report = reports[primary]
    key = report["mapping"].get(report["primary"], {}).get("forecast")
    if key is None or report["models"][key]["mathematical_grade"] != "supported":
        return {"status": "unsupported_mathematical_role"}
    proposed = report["models"][key]
    roles = _roles(proposed)
    if len(roles) != 1:
        return {"status": "no_unique_required_role", "roles": roles}
    claim = roles[0]
    candidates = probes.inventory(reports)
    labels = {}
    target = None
    for code, item in sorted(candidates.items()):
        if claim not in _roles(item):
            continue
        matches = [
            f["participants"]
            for f in item["findings"]
            if all(f["claim"].get(k) == v for k, v in claim.items())
        ]
        if len(matches) != 1 or len(matches[0]) != 1:
            return {"status": "ambiguous_actor", "claim": claim}
        labels[code] = {"actor": matches[0][0], "records": item["labels"]}
        if any(
            t["interpretation"] == primary and t["key"] == key for t in item["labels"]
        ):
            target = code
    if target is None:
        raise ValueError("Missing proposed equations")
    return {
        "status": "nominated",
        "claim": claim,
        "models": labels,
        "proposed": target,
        "competing": sorted(set(labels) - {target}),
    }


def _read(
    source: Path, case: str, training: dict, interpretations: dict, primary: str
) -> tuple:
    reports = {}
    if not re.fullmatch("packet_[0-9a-f]{16}", case):
        raise ValueError("Invalid packet")
    packet = source / "entry/inputs" / case
    for mode in sorted(training["cases"]):
        if not re.fullmatch("[a-z_]+", mode):
            raise ValueError("Invalid mode")
        folder = source / "training/cases" / mode / case
        pin = interpretations["mapping"][f"{mode}/{case}"]
        r = ids.read(folder / "interpretation.json", pin)
        if (
            r["method"] != explain.source()
            or r["selection"] != training["cases"][mode][case]
        ):
            raise ValueError("Changed interpretation or selected fit")
        t, result = forecast.model(packet, folder, r["selection"])
        expected = explain.chosen(result)
        mapping = {
            k: {role: ids.content_hash(x) for role, x in d.items()}
            for k, d in expected.items()
        }
        if mapping != r["mapping"] or any(
            r["models"][mapping[k][role]]["fit"] != x["fit"]
            for k, d in expected.items()
            for role, x in d.items()
        ):
            raise ValueError("Incompatible fitted models")
        reports[pin] = r
    return t, reports, interpretations["mapping"][f"{primary}/{case}"]


def propose(t, reports: dict, primary: str) -> dict:
    """Choose the question, participants, rivals and assessment locations."""
    item = nominate(reports, primary)
    if item["status"] != "nominated":
        return item
    pool = probes.inventory(reports)
    traces = {}
    for model in (item["proposed"], *item["competing"]):
        actor = item["models"][model]["actor"]
        hashes = {}
        for resolution, parts in PARTS.items():
            trace = channels.trace(t, pool[model]["fit"], parts)[actor]
            hashes[resolution] = ids.content_hash(trace.tolist())
            if resolution == "refined":
                traces[model] = trace
        item["models"][model]["trace"] = hashes
    traces["proxy"] = public_proxy(t.rows)
    clocks = [np.asarray(r["time"], float) for r in t.rows]
    groups = [channels.schedule_key(integrate.inputs(r)) for r in t.rows]
    return item | {
        "events": [r["trajectory_id"] for r in t.rows],
        "groups": groups,
        "lengths": list(map(len, clocks)),
        "sampling": sampling.design(clocks, groups, traces),
        "proxy": traces["proxy"].tolist(),
    }


def disjoint(source: Path, dest: Path) -> None:
    if (
        source.is_symlink()
        or dest.is_symlink()
        or source.resolve().is_relative_to(dest.resolve())
        or dest.resolve().is_relative_to(source.resolve())
    ):
        raise ValueError("Use disjoint regular input and output directories")


def commit(
    source: Path,
    dest: Path,
    train_pin: str,
    interpret_pin: str,
    *,
    primary: str = "hybrid",
    verify: bool = False,
) -> str:
    """Write or replay the roster before opening a single sensor receipt."""
    disjoint(source, dest)
    training = ids.read(source / "training/lock.json", train_pin)
    interpretations = ids.read(source / "physical/interpretations.json", interpret_pin)
    cases = sorted(training["cases"][primary])
    if (
        not cases
        or interpretations["selection"] != train_pin
        or any(sorted(roster) != cases for roster in training["cases"].values())
    ):
        raise ValueError("Unmatched task rosters")
    with _lock(dest):
        manifest = {
            "training": train_pin,
            "interpretations": interpret_pin,
            "primary": primary,
            "code": files(),
        }
        record(dest, "inputs", manifest, verify)
        roster = {}
        for case in sorted(cases, reverse=verify):
            info = _read(source, case, training, interpretations, primary)
            design = propose(*info)
            pins = {
                m: interpretations["mapping"][f"{m}/{case}"] for m in training["cases"]
            }
            roster[case] = record(
                dest / "cases" / case,
                "design",
                design
                | {"pins": pins, "packet": case, "inputs": ids.content_hash(manifest)},
                verify,
            )
        return record(dest, "design", manifest | {"cases": roster}, verify)


def linked(design: dict, audits: dict) -> tuple[str | None, str]:
    """Check independently registered physical links and both simulation grids."""
    if design["status"] != "nominated":
        return None, design["status"]
    if not audits or sorted(audits) != sorted(design["pins"].values()):
        raise ValueError("Missing sensor receipt")
    ref = next(iter(audits.values()))
    for k, a in audits.items():
        if (
            a["interpretation"] != k
            or a["method"] != sensors.sources()
            or any(a[f] != design[f] for f in ("events", "lengths", "groups"))
            or any(a[f] != ref[f] for f in ("packet", "references", "observations"))
        ):
            raise ValueError("Incompatible physical measurements")
    links = [
        k
        for k, v in ref["references"].items()
        if probe_readings._linked(design["claim"], v)
    ]
    if len(links) != 1:
        return None, "no_unique_sensor_link"
    sensor = links[0]
    for item in design["models"].values():
        actor = item["actor"]
        for tag in item["records"]:
            row = audits[tag["interpretation"]]["models"][tag["key"]]
            for version, parts in PARTS.items():
                snap = row[version]
                if (
                    snap["status"] != "ready"
                    or snap["parts"] != parts
                    or snap["sensors"][sensor]["assignment"]["eligible"] != [actor]
                ):
                    return None, "unverified_participant"
                if (
                    ids.content_hash(snap["coordinates"][actor])
                    != item["trace"][version]
                ):
                    raise ValueError("Different physical participant trace")
    return sensor, "linked"


def signals(design: dict, audits: dict, version: str) -> dict[str, np.ndarray]:
    """Restore exactly the prespecified competing traces after checking linkage."""
    traces = {}
    for model in (design["proposed"], *design["competing"]):
        item = design["models"][model]
        tag = item["records"][0]
        reading = audits[tag["interpretation"]]["models"][tag["key"]][version]
        traces[model] = np.array(reading["coordinates"][item["actor"]], float)
    traces["proxy"] = np.array(design["proxy"], float)
    return traces


def assessment_data(
    design: dict,
    audits: dict,
    version: str,
    ix: list[int],
) -> tuple[Panel, dict]:
    traces = signals(design, audits, version)
    labels = [
        "proposed",
        *[f"alternative_{k + 1}" for k in range(len(traces) - 2)],
        "proxy",
    ]
    named = dict(zip(labels, traces.values(), strict=True))
    return Panel(tuple(Space.affine(k, v[ix]) for k, v in named.items())), named
