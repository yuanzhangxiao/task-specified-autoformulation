"""Independent post-release verification. Require both external raw file hashes."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids

from . import registry, statistics


def _locked(path: Path, pin: str) -> dict:
    if ids.sha(path) != pin:
        raise ValueError("Unexpected file digest")
    return json.loads(path.read_bytes())


def _factorial(batch: list[dict]) -> dict:
    """Check the public factorial design using equalities between schedules."""
    events = {row["slot"]: row["schedule"] for row in batch}
    if len(events) != 4 or len(batch) != 4 or set(events) != {"0", "1", "2", "3"}:
        raise ValueError("Unexpected schedule roster")
    for key in ("time", "initial", "covariates"):
        if any(v[key] != events["0"][key] for v in events.values()):
            raise ValueError("Unmatched designs")
    profiles = {s: v["inputs"] | v["auxiliaries"] for s, v in events.items()}
    if any(
        set(row) != set(profiles["0"]) or len(row) != 2 for row in profiles.values()
    ):
        raise ValueError("Need two supplied signals")
    names = set()
    for pairs in statistics.CONTRASTS.values():
        varied = [
            {k for k in profiles[a] if profiles[a][k] != profiles[b][k]}
            for a, b in pairs
        ]
        if varied[0] != varied[1] or len(varied[0]) != 1:
            raise ValueError("Missing one-signal contrast")
        names.update(varied[0])
    if len(names) != 2:
        raise ValueError("Missing independent variation")
    return events


def _forecast(value: dict, batch: dict, domains: dict, method: dict) -> dict:
    """Check the actual curves and coverage independently of the issuing wrappers."""
    if value["model"] != method["model"] or set(value["responses"]) != set(batch):
        raise ValueError("Changed model or events")
    result = {}
    for slot, design in batch.items():
        item = value["responses"][slot]
        rec = item["forecast"]
        curve = rec["curve"]
        fall = curve["fallback"]
        if (
            item["design"] != ids.content_hash(design)
            or set(curve["targets"]) != set(domains)
            or curve["time"] != design["time"]
            or type(fall) is not bool
            or fall != bool(rec["issues"])
            or rec["served"] != ("persistence" if fall else rec["selected"])
            or (method["formal"] and not fall) != rec["supported"]
        ):
            raise ValueError("Unmatched method or unsupported substitution")
        for name, v in curve["targets"].items():
            if (
                v[0] != design["initial"][name]
                or len(v) != len(design["time"])
                or not all(map(math.isfinite, v))
                or (fall and any(x != v[0] for x in v))
                or domains[name] not in ("nonnegative", "unspecified")
                or (domains[name] == "nonnegative" and min(v) < 0)
            ):
                raise ValueError("Invalid forecast, target domain or persistence")
        result[slot] = rec
    return result


def check_training(cases: dict, entry: dict, plate: dict) -> dict:
    changes = Counter()
    for key in cases:
        models = entry[key]
        for rep in registry.REPS:
            labels = [f"{name}.s{rep}" for name in ("frozen", "library", "successor")]
            old, lib, new = [models[k] for k in labels]
            if lib["invitation"] != new["invitation"]:
                raise ValueError("Not the same invitation")
            if not lib["invitation"] and plate[key][labels[1]] != plate[key][labels[2]]:
                raise ValueError("Divergent outcomes without invitation")
            for name, other in (("library", lib), ("frozen", old)):
                changes[name + "_formal_lost"] += int(
                    other["formal"] and not new["formal"]
                )
                changes[name + "_formal_gained"] += int(
                    new["formal"] and not other["formal"]
                )
                first = plate[key][name + f".s{rep}"]["events"]
                last = plate[key][labels[-1]]["events"]
                for s, v in first.items():
                    changes[name + "_support_lost"] += int(
                        v["supported"] and not last[s]["supported"]
                    )
                    changes[name + "_new_fallback"] += int(
                        not v["fallback"] and last[s]["fallback"]
                    )
                    changes[name + "_support_gained"] += int(
                        last[s]["supported"] and not v["supported"]
                    )
                    changes[name + "_avoided_fallback"] += int(
                        v["fallback"] and not last[s]["fallback"]
                    )
    return dict(changes)


def outcome(summary: dict, changes: dict) -> dict:
    main = summary["comparisons"]["successor-frozen"]["nmse"]
    attribution = summary["comparisons"]["successor-library"]["nmse"]
    # Incomplete comparison cannot reach this function in the complete-case reader.
    conditions = {
        "no_lost_formal_support": changes["frozen_formal_lost"] == 0,
        "no_lost_emitted_support": changes["frozen_support_lost"] == 0,
        "no_new_fallback": changes["frozen_new_fallback"] == 0,
        "material_improvement": main["material"] == "gain",
        "beats_library": attribution["delta"] < 0,
        "beats_frozen_omitting_each_family": main["families"]["leave_range"][1] < 0,
        "beats_library_omitting_each_family": attribution["families"]["leave_range"][1]
        < 0,
    }
    return {
        "meets_registered_conditions": all(conditions.values()),
        "criteria": conditions,
    }


def run(
    panel: Path,
    root: Path,
    training_pin: str,
    issued_pin: str,
    reference: Path,
    truth_pin: str,
) -> dict:
    """Read actual outcomes only here, after validating the committed forecast file."""
    issued = root / "issued"
    lock = _locked(issued / "lock.json", issued_pin)
    report = p.load(issued / "submission.json")
    if report["submission"] != lock or lock["arms"] != list(registry.ARMS):
        raise ValueError("Roster mismatch")
    trained = p.load(root / "analysis/training.json", training_pin)
    if trained["training"] != report["training"]:
        raise ValueError("Different training set")
    cases = registry.cases(panel, lock["manifest_sha256"])
    records = {(v["id"], v["arm"]): v for v in lock["records"]}
    if (
        set(records) != {(k, a) for k in cases for a in registry.ARMS}
        or len(records) != len(lock["records"])
        or any("failure" in r for r in records.values())
    ):
        raise ValueError("No complete comparison. Retain failures separately.")
    truth = _locked(reference, truth_pin)["systems"]
    if set(truth) != set(cases) or set(trained["cases"]) != set(cases):
        raise ValueError("Unexpected answers")
    families = {}
    cells = {}
    for key, item in cases.items():
        registry.packet_identity(panel, item)
        packet, _ = registry.public_paths(panel, item)
        request = _locked(panel / item["schedules"], item["sha256"]["schedules"])
        if request["packet"] != packet.name:
            raise ValueError("Different system")
        batch = _factorial(request["batch"])
        task = p.read(packet / "task.json")["value"]
        domains = {
            c["name"]: c["domain"] for c in task["channels"] if c["role"] == "targets"
        }
        scales = statistics.variance(p.read(packet / "train.json")["value"]["rows"])
        ref = truth[key]
        if (
            set(scales) != set(ref["targets"])
            or set(scales) != set(domains)
            or any(
                not math.isclose(v, ref["training_variance"][k], rel_tol=1e-11)
                for k, v in scales.items()
            )
        ):
            raise ValueError("Different scales")
        families[key] = ref["family"]
        if any(len(v) != len(batch) for v in ref["targets"].values()):
            raise ValueError("Incomplete reference")
        exact = {
            s: {
                "time": q["time"],
                "targets": {k: v[int(s)] for k, v in ref["targets"].items()},
            }
            for s, q in batch.items()
        }
        group = {}
        for arm in registry.ARMS:
            row = records[key, arm]
            path = issued / key / arm / "forecasts.json"
            if row["path"] != path.relative_to(issued).as_posix():
                raise ValueError("Wrong prediction path")
            guesses = _forecast(
                _locked(path, row["sha256"]), batch, domains, trained["cases"][key][arm]
            )
            group[arm] = statistics.score(scales, exact, guesses)
        cells[key] = group
    transitions = check_training(cases, trained["cases"], cells)
    aggregate = statistics.summarize(cells, families)
    payload = {
        "inputs": {"assigned": training_pin, "issued": issued_pin, "truth": truth_pin},
        "cases": cells,
        "families": families,
        "transitions": transitions,
        "summary": aggregate,
        "recommendation": outcome(aggregate, transitions),
    }
    digest = ids.write(root / "analysis/recount.json", payload)[ids.DIGEST]
    return {
        "recount": digest,
        "systems": len(cells),
        "assessment": payload["recommendation"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("panel", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("training_evidence")
    parser.add_argument("submission_sha256")
    parser.add_argument("reference", type=Path)
    parser.add_argument("reference_sha256")
    args = parser.parse_args()
    result = run(
        args.panel,
        args.root,
        args.training_evidence,
        args.submission_sha256,
        args.reference,
        args.reference_sha256,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
