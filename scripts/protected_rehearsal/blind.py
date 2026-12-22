"""Repeat the complete post-compilation search after reversing lexical order."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import labels, protocol, records
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import run


def _fact(lookup, triple):
    source, target, mode = triple
    return [lookup(source), lookup(target), mode]


def _transport(payload, alias):
    """Translate every named constraint consulted by the numerical balance audit."""
    if not payload:
        return None
    original = deepcopy(payload)
    g = original["model"]["graph"]
    c = original["contract"]
    c["clauses"] = [[_fact(alias, v) for v in clause] for clause in c["clauses"]]
    c["forbidden"] = [_fact(alias, f) for f in c["forbidden"]]
    c["unvaried"] = list(map(alias, c["unvaried"]))
    if c.get("removal"):
        for name in ("driver", "stock", "baseline"):
            c["removal"][name] = alias(c["removal"][name])
    g["targets"] = list(map(alias, g["targets"]))
    g["driver"]["driver"] = alias(g["driver"]["driver"])
    for r in g["external"]:
        r["name"] = alias(r["name"])
    if g["loss"]:
        g["loss"]["name"] = alias(g["loss"]["name"])
    return original


def anonymize(study, proof):
    """Blind numerical roles and graph metadata together. Reuse no selected edit."""
    blind = labels.anonymize(study)
    mapping = {}
    for a, b in [
        (study.team.law.levels, blind.team.law.levels),
        (study.team.law.targets, blind.team.law.targets),
        (study.record["domains"], blind.record["domains"]),
        *[
            (study.rows[0][k], blind.rows[0][k])
            for k in ("inputs", "auxiliaries", "covariates")
        ],
    ]:
        for x, y in zip(a, b, strict=True):
            if mapping.setdefault(x, y) != y:
                raise ValueError("Inconsistent coordinate renaming")

    def alias(x):
        return mapping.setdefault(x, f"other{len(mapping):04d}")

    def init(v):
        if not isinstance(v, dict):
            return v
        q = v.copy()
        if v.get("mode") == "map":
            for k in ("public_initials", "state_initials"):
                q[k] = list(map(alias, v[k]))
        if v.get("mode") == "observed_initial":
            q["channel"] = alias(v["channel"])
        return q

    metadata = study.record
    graph = {alias(k): list(map(alias, v)) for k, v in metadata["dependencies"].items()}
    eq = {
        alias(k): alias(v) for k, v in metadata["equations"].get("symbols", {}).items()
    }
    layout = {k: sorted(map(alias, v)) for k, v in metadata["layout"].items()}
    record = blind.record | {
        "graph_scope": metadata["graph_scope"],
        "method": metadata["method"],
        "layout": layout,
        "dependencies": graph,
        "equations": {"symbols": eq},
        "initials": {alias(k): init(v) for k, v in metadata["initials"].items()},
    }
    c = proof["contract"]
    clauses = {
        "scope": c["scope"],
        "targets": sorted(map(alias, c["targets"])),
        "required": [[_fact(alias, v) for v in q] for q in c["required"]],
        "excluded": [_fact(alias, v) for v in c["excluded"]],
        **{
            k: {alias(x): v for x, v in c.get(k, {}).items()}
            for k in ("absolute_bounds", "gaussian_sd")
        },
    }
    events = {
        x["trajectory_id"]: y["trajectory_id"]
        for x, y in zip(study.rows, blind.rows, strict=True)
    }
    witnesses = [
        w
        | {
            "target": alias(w["target"]),
            "pair": list(map(events.__getitem__, w["pair"])),
            "any_of": [_fact(alias, v) for v in w["any_of"]],
        }
        for w in proof["witnesses"]
    ]
    public = content_hash([clauses, blind.rows])
    record["origin"] = {"public": public}
    record["artifact_sha256"] = content_hash(record)
    certified = proof | {"contract": clauses, "public": public, "witnesses": witnesses}
    contract = blind.team.contract
    payload = _transport(contract.transport_payload, alias)
    system = replace(blind.team, contract=replace(contract, transport_payload=payload))
    if len(mapping) != len(set(mapping.values())):
        raise ValueError("Non-injective alias map")
    return replace(blind, team=system, record=record), certified, mapping


def _signature(value, alias):
    """Include solver work, coordinates, fitted vectors and every admission outcome."""

    def link(r):
        return (r | {"driver": alias(r["driver"])}) if r else None

    focus = value["recovery"]["focus"]
    slots = []
    for s in value["slots"]:
        o = s.get("offer")
        slots.append(
            {
                "work": [
                    s.get(x)
                    for x in (
                        "tag",
                        "from",
                        "status",
                        "calls",
                        "derivative_replays",
                        "integrations",
                        "coords",
                        "log_span",
                        "steps",
                        "term",
                    )
                ],
                "offer": (o | {"route": link(o["route"])}) if o else None,
                "checks": [
                    [
                        q["id"],
                        q["nmse"],
                        q["z"],
                        bool(q["violations"]),
                        bool(q.get("added_checks")),
                    ]
                    for q in s["audits"]
                ],
            }
        )
    return {
        "outcome": value["recovery"]["outcome"],
        "focus": [
            alias(focus["driver"]),
            alias(focus["target"]),
            focus["peak_time"],
            focus["observed"],
        ]
        if focus
        else None,
        "grid": value.get("grid"),
        "slots": slots,
        "chosen": {
            n: [
                q["id"],
                q["model"],
                link(q.get("route")),
                q["review"]["report"]["nmse"],
            ]
            for n, q in value["stages"].items()
        },
    }


def compare(old, new, mapping):
    one, two = _signature(old, mapping.__getitem__), _signature(new, lambda x: x)
    return {key: one[key] == two[key] for key in one} | {
        "applicable": old["status"] == "assessed" and new["status"] == "assessed",
        "slots_tested": len(two["slots"]),
        "different_slots": [
            i
            for i, (a, b) in enumerate(zip(one["slots"], two["slots"], strict=False))
            if a != b
        ],
    }


def _job(root, public, name, ref, manifest, pin):
    _, _, proof, study = run.case(root, public, name, ref)
    if study is None:
        return {"applicable": False, "reason": "unavailable_equation_adapter"}
    blind, claims, mapping = anonymize(study, proof)
    folder, key = protocol.assignment(root / "blinded", pin, ref)
    with _lock(folder):
        again = run.select(blind, claims, folder, key)
        # Look at original decisions only after completing the blind search.
        baseline = run.load(root, ref, manifest, name)
        value = compare(baseline, again, mapping)
        receipt = sealed_write(
            folder / "decision.json",
            locks.plain(
                {
                    "key": key,
                    "decisions": again,
                    "receipts": run.receipts(folder),
                }
            ),
        )
    print("renamed", name, value.get("chosen"), value.get("slots"), flush=True)
    return value | {"receipt": receipt["artifact_sha256"]}


def verify(root: Path, public: Path, workers: int = 1):
    refs, ledger = run.roster(root)
    dest = root / "blinded"
    cold.separate(dest, [public])
    with _lock(dest):
        code = run.identity("blind") | {"labels": records.sources("labels")}
        pin = locks.pin(dest, {"source": ledger["artifact_sha256"]}, code)
        jobs = {k: (root, public, k, v, ledger, pin) for k, v in refs.items()}
        table = execute(_job, jobs, workers)
        if code != (run.identity("blind") | {"labels": records.sources("labels")}):
            raise ValueError("Changed comparison program")
        return sealed_write(
            dest / "results.json",
            {"plan": pin, "source": ledger["artifact_sha256"], "tasks": table},
        )


def read(root: Path):
    refs, ledger = run.roster(root)
    directory = root / "blinded"
    code = run.identity("blind") | {"labels": records.sources("labels")}
    policy = cold.check_plan(directory, {"source": ledger["artifact_sha256"]}, code)
    check = sealed_read(directory / "results.json")
    if (
        check["source"] != ledger["artifact_sha256"]
        or check["plan"] != policy
        or set(check["tasks"]) != set(refs)
    ):
        raise ValueError("Different blind assignment")
    for name, row in check["tasks"].items():
        if "receipt" in row:
            path, key = protocol.assignment(directory, policy, refs[name])
            run.check_folder(path, key, row["receipt"])
        elif row["applicable"]:
            raise ValueError("Missing blind receipt")
    return check
