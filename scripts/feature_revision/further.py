"""Score further structural edits separately, holding the earlier study fixed."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import detached, run
from scripts.shape_screen import assemble

from . import assessment as a
from . import depth, ledger, second_edit


def _decisions(dest, fold, prefix):
    """Bind both the added work and any changed recommendation to the second fit."""
    where = dest / "continuation" / fold
    key = cold.check_plan(
        where, {"depth": prefix["artifact_sha256"]}, second_edit.identity()
    )
    record = sealed_read(where / "manifest.json")
    if record["plan"] != key or record["tasks"].keys() != prefix["tasks"].keys():
        raise ValueError("Different continuation plan")
    return record


def _verify(case: dict, previous: dict, row: dict) -> None:
    if (
        row["source"] != previous["artifact_sha256"]
        or set(row["receipts"]) != set(row.get("extra", []))
        or (row["outcome"] == "edit") != bool(row.get("model"))
    ):
        raise ValueError("Unverified extra work")
    if row["outcome"] == "edit" and (
        row["reasons"]
        or row["model"]["rule"] != row["winner"]["rule"]
        or previous["following"] is not None
        or previous["first"] is None
        or case["arms"][depth.SECOND] != previous["first"]
    ):
        raise ValueError("Different predecessor or unaccepted change")


def _replay(where, packet, full, predecessor, new, out, pin):
    """Issue predictions on the same schedule and reproduce both reference digests."""
    directory = where / packet["public"]
    selection = sealed_read(directory / "selection.json")
    if selection["scales"] != packet["scales"]:
        raise ValueError("Changed training normalization")
    rows = [r for r in full if r["trajectory_id"] in packet["rows"]]
    if [r["trajectory_id"] for r in rows] != packet["rows"]:
        raise ValueError("Different omitted schedule")
    chosen = {
        k: {"primary": m["rule"], "graph": m["graph"]}
        for k, m in (("prior", predecessor), ("further", new))
    }
    batch = a._issue(
        directory,
        selection["artifact_sha256"],
        chosen,
        [inputs(r) for r in rows],
        out,
        pin,
    )
    original = packet["scores"][a.BEFORE]
    prior = packet["scores"][packet["arms"][depth.SECOND]]
    if (
        content_hash(batch[a.BEFORE]) != original["digest"]
        or content_hash(batch["prior"]) != prior["digest"]
    ):
        raise ValueError("Reference forecast changed")
    result = a.assess(rows, batch["further"], packet["scales"], packet["targets"])
    result["paired"] = a._annotate(original, result)
    step = a._annotate(prior, result)
    ledger._gains(result)
    return {"scores": result, "additional": step}


def _replace(counts: dict, updated: dict) -> dict:
    """Accumulate the size differences and score all changes against the original."""
    if updated["terms"] != 1 or updated["events"] != counts["events"]:
        raise ValueError("Invalid incremental revision")
    growth = ("terms", "added_states", "constants")
    return updated | {k: counts[k] + updated[k] for k in growth}


def build(root: Path, public: Path, dest: Path, omitted: bool) -> dict:
    scope = "omitted" if omitted else "fitted"
    verified, cases = a.read(dest / scope)
    original = sealed_read(dest / "results" / (scope + ".json"))
    if original["evidence"] != verified["artifact_sha256"] or original[
        "source"
    ] != detached._digest(Path(ledger.__file__)):
        raise ValueError("Unverified earlier study")
    bases = ledger.openings(dest, root, verified)
    records = {f: _decisions(dest, f, d["second"]) for f, d in bases.items()}
    refs = {
        f: assemble.index(d["base"].parent.parent / "source")["tasks"]
        for f, d in bases.items()
    }
    plan = {
        "earlier": original["artifact_sha256"],
        "continuations": {f: v["artifact_sha256"] for f, v in records.items()},
        "implementation": detached._digest(Path(__file__)),
    }
    work, outcomes, entries, changes = Counter(), Counter(), {}, []
    for (fold, name), case in cases.items():
        entry = original["tasks"][fold][name]
        entries[fold, name] = entry
        expanded, _, previous = ledger.rows(dest, fold, bases[fold], name, case)
        path, key = protocol.assignment(
            dest / "continuation" / fold, records[fold]["plan"], refs[fold][name]
        )
        receipt = records[fold]["tasks"][name]
        saved = run.check_folder(path, key, receipt)
        _verify(case, previous, saved)
        work.update(fits=len(saved["receipts"]), calls=saved.get("calls", 0))
        outcomes[saved["outcome"]] += 1
        if saved["outcome"] != "edit":
            continue
        predecessor = expanded["choices"][previous["first"]]
        tag = verified["inputs"]["all_inputs"][name]
        _, rows = assemble.read_public(public / name, tag)
        replay = _replay(
            bases[fold]["base"].parent,
            case,
            rows,
            predecessor,
            saved["model"],
            dest / "further" / scope / fold / case["public"],
            content_hash(plan),
        )
        changes.append({"fold": fold, "name": name, "receipt": receipt, **replay})
        # Only this arm is used from the copy for the incremental comparisons.
        item = entry["arms"][depth.SECOND]
        updated = ledger.comparison(
            replay["scores"], saved["model"], predecessor, {}, case["scores"][a.BEFORE]
        )
        item["counts"] = _replace(item["counts"], updated)
    if any(work[k] != sum(r[k] for r in records.values()) for k in ("fits", "calls")):
        raise ValueError("Inconsistent incremental costs")
    summary = ledger.summary(entries)[depth.SECOND]
    counts = summary["counts"]
    visible = (
        "events",
        "fallback",
        "qualified",
        "identified",
        "gained",
        "lost",
        "terms",
        "constants",
        "added_states",
        "individual",
        "tests",
        "error_lower",
        "error_higher",
    )
    return sealed_write(
        dest / "results" / (scope + "-further.json"),
        locks.plain(
            {
                **plan,
                "cost_increase": dict(work),
                "outcomes": dict(outcomes),
                "changes": changes,
                "variants": summary["variants"],
                "panels": summary["panels"],
                "counts": {k: counts[k] for k in visible},
            }
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "public", "dest"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--omitted", action="store_true")
    data = build(**vars(cli.parse_args()))
    print(data["cost_increase"], data["counts"], data["variants"])
