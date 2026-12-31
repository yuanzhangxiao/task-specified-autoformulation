"""Score complete, sealed submissions after independent release of references."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.scratch_transfer import recount as old
from scripts.scratch_transfer import registry
from scripts.scratch_transfer import statistics as metrics

from . import statistics, study


def service(record: dict) -> str:
    if not record["curve"]["fallback"]:
        return "primary"
    if record["served"] == "persistence":
        return "persistence"
    if record["served"].startswith("fit-"):
        return "archived"
    if record["served"].startswith("invariant-"):
        return "numerical"
    raise ValueError("Unknown service identity")


def _extended(tag, body, batch, domains, row, trace):
    if (
        row["model"] != body["model"]
        or set(body["responses"]) != set(batch)
        or trace["model"] != row["model"]
        or set(trace["rejected"]) != set(batch)
        or trace["forecast"] != body[p.SEAL]
    ):
        raise ValueError("Unmatched decisions or issuance logs")
    order = [row["primary"], *row["replacements"], "persistence"]
    if len(order) != len(set(order)):
        raise ValueError("Ambiguous substitute")
    responses = {}
    for slot, q in batch.items():
        entry = body["responses"][slot]
        f = entry["forecast"]
        curve = f["curve"]
        attempts = trace["rejected"][slot]
        if (
            entry["design"] != ids.content_hash(q)
            or set(curve["targets"]) != set(domains)
            or q["time"] != curve["time"]
            or f["selected"] != order[0]
            or len(attempts) >= len(order)
            or [a["id"] for a in attempts] != order[: len(attempts)]
            or any(not a["issues"] for a in attempts)
            or f["issues"] != (attempts[0]["issues"] if attempts else [])
            or f["served"] != order[len(attempts)]
            or f["served"] == "none"
            or curve["fallback"] is not bool(attempts)
            or f["supported"] is not (row["formal"] and not attempts)
        ):
            raise ValueError(f"Invalid serving history for {tag}")
        for key, values in curve["targets"].items():
            if (
                len(values) != len(q["time"])
                or values[0] != q["initial"][key]
                or not all(map(math.isfinite, values))
                or domains[key] not in ("signed", "nonnegative", "unspecified")
                or (domains[key] == "nonnegative" and min(values) < 0)
                or (service(f) == "persistence" and any(v != values[0] for v in values))
            ):
                raise ValueError("Invalid target or fallback")
        responses[slot] = f
    return responses


def _score_case(panel, root, key, item, reference, rows, timers, methods):
    registry.packet_identity(panel, item)
    packet, _ = registry.public_paths(panel, item)
    request = old._locked(panel / item["schedules"], item["sha256"]["schedules"])
    if request["packet"] != packet.name:
        raise ValueError("Wrong request")
    batch = old._factorial(request["batch"])
    channels = p.read(packet / "task.json")["value"]["channels"]
    domains = {c["name"]: c["domain"] for c in channels if c["role"] == "targets"}
    scales = metrics.variance(p.read(packet / "train.json")["value"]["rows"])
    if (
        set(domains) != set(scales)
        or set(reference["targets"]) != set(scales)
        or set(reference["training_variance"]) != set(scales)
        or any(
            not math.isclose(v, reference["training_variance"][k], rel_tol=1e-11)
            for k, v in scales.items()
        )
        or any(len(v) != len(batch) for v in reference["targets"].values())
    ):
        raise ValueError("Invalid released data or training scale")
    targets = {
        s: {
            "time": q["time"],
            "targets": {n: vs[int(s)] for n, vs in reference["targets"].items()},
        }
        for s, q in batch.items()
    }
    if any(
        v[0] != batch[s]["initial"][n]
        for s, entry in targets.items()
        for n, v in entry["targets"].items()
    ):
        raise ValueError("Initial values disagree with released schedules")
    scores = {}
    for tag in study.registered():
        row = rows[key, tag]
        if row["path"] != f"{key}/{tag}/forecasts.json":
            raise ValueError("Wrong issued route")
        rec = old._locked(root / "issued" / row["path"], row["sha256"])
        if rec["questions"] != ids.content_hash(request):
            raise ValueError("Unexpected request identity")
        method = methods[tag]
        extended = "primary" in method
        if extended:
            trace = p.load(
                root / "service" / key / (tag + ".json"),
                timers[key + "/" + tag.split(".")[1]][tag],
            )
            f = _extended(tag, rec, batch, domains, method, trace)
        else:
            f = old._forecast(rec, batch, domains, method)
        scores[tag] = metrics.score(scales, targets, f)
        for slot, v in f.items():
            attempts = (
                len(trace["rejected"][slot]) if extended else int(bool(v["issues"]))
            )
            scores[tag]["events"][slot].update(
                route=service(v), issues=v["issues"], rejected=attempts
            )
    return scores


def run(
    panel: Path, root: Path, evidence: str, issued: str, reference: Path, truth: str
):
    """Inputs include independent external pins for both forecasts and outcomes."""
    train = ids.read(root / "analysis/training.json", evidence)
    locked = p.load(root / "training/lock.json", train["training"])
    submission = old._locked(root / "issued/lock.json", issued)
    receipt = p.load(root / "issued/submission.json")
    if (
        submission != receipt["submission"]
        or receipt["training"] != train["training"]
        or submission["version"] != 1
        or submission["arms"] != study.registered()
        or locked["arms"] != submission["arms"]
        or locked["manifest"] != submission["manifest_sha256"]
    ):
        raise ValueError("Mismatch in issued or trained methods")
    items = registry.cases(panel, locked["manifest"])
    rows = {(r["id"], r["arm"]): r for r in submission["records"]}
    if (
        len(rows) != len(submission["records"])
        or any("failure" in row for row in rows.values())
        or set(rows) != {(s, m) for s in items for m in locked["arms"]}
    ):
        raise ValueError("Incomplete roster, full-panel estimates withheld")
    released = old._locked(reference, truth)["systems"]
    if set(released) != set(items) or set(train["cases"]) != set(items):
        raise ValueError("Different reference systems")
    families = {k: v["family"] for k, v in released.items()}
    cells = {
        k: _score_case(
            panel, root, k, item, released[k], rows, receipt["logs"], train["cases"][k]
        )
        for k, item in items.items()
    }
    stats = statistics.summarize(cells, families)
    result = {
        "inputs": {"assigned": evidence, "issued": issued, "truth": truth},
        "source": {
            module.relative_to(ids.PROJECT).as_posix(): ids.sha(module)
            for module in (
                Path(__file__).resolve(),
                Path(statistics.__file__),
                Path(metrics.__file__),
                Path(statistics.old.__file__),
                Path(old.__file__),
            )
        },
        "cases": cells,
        "families": families,
        "summary": stats,
    }
    digest = ids.write(root / "analysis/recount.json", result)[ids.DIGEST]
    return {
        "recount": digest,
        "systems": len(cells),
        "models": len(rows),
        "mean_nmse": {k: v["mean"] for k, v in stats["methods"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("panel", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("evidence")
    parser.add_argument("issued")
    parser.add_argument("reference", type=Path)
    parser.add_argument("truth")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
