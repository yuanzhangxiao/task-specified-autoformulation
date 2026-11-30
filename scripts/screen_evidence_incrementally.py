"""Replay short-circuit family certificates using T2 and basin fitting events."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Hashable, Iterable
from fractions import Fraction
from math import isfinite
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.trajectory_function_fitting import _rows
from scripts import evidence_decision_panels as archived
from scripts import screen_t2_disposal_dependencies as t2
from scripts.construction_functions import file_hash
from scripts.matched_equation_experiment import _registered

ROOT = archived.OUTPUT / "decision-guarantees-20261129/screens"
TOLERANCES = (0.0001, 0.001, 0.01)
Point = tuple[int, int]


def head_order(intervals: list[dict]) -> list[dict]:
    """Alternate high and low starting heads using only observed levels."""
    sorted_rows = sorted(
        intervals, key=lambda r: (-r["heads"][0], r["event"], r["times"][0])
    )
    return [
        sorted_rows[i // 2 if i % 2 == 0 else -(i // 2 + 1)]
        for i in range(len(sorted_rows))
    ]


def basin_screen(
    ordered: list[dict], power: float, tolerance: float, limit: int | None = None
) -> dict:
    """Stop once two necessary gain intervals have empty intersection."""
    if limit is not None and limit < 0:
        raise ValueError("Negative probe limit")
    # Uphold the reference requirements even when the input is empty.
    archived.dry_check([], power, tolerance)
    lower, upper = 0.0, float("inf")
    low_record = high_record = None
    visited = 0
    for rec in ordered:
        if visited == limit:
            return {"status": "pending", "intervals_evaluated": visited}
        visited += 1
        bound = archived.dry_check([rec], power, tolerance)
        if bound["k_max"] is None:
            continue
        if low_record is None or bound["k_min"] > lower:
            lower, low_record = bound["k_min"], rec
        if bound["k_max"] < upper:
            upper, high_record = bound["k_max"], rec
        if lower > upper:
            if upper >= 0:
                archived._verify_gap(
                    low_record, high_record, (lower + upper) / 2, power, tolerance
                )
            # For a negative upper bound dry_check already verified the single
            # interval is impossible for every nonnegative coefficient.
            return {
                "status": "certified_reject",
                "intervals_evaluated": visited,
                "k_min": lower,
                "k_max": upper,
                "lower_witness": low_record,
                "upper_witness": high_record,
            }
    return {
        "status": "inconclusive",
        "intervals_evaluated": visited,
        "k_min": lower,
        "k_max": None if upper == float("inf") else upper,
    }


def equality_screen(
    signatures: Iterable[tuple[Hashable, Point]],
    response: Callable[[Point], Fraction],
    tolerance: float,
    limit: int | None = None,
) -> dict:
    """Read a group's response only when a second equal argument arrives."""
    if not isfinite(tolerance) or tolerance < 0 or (limit is not None and limit < 0):
        raise ValueError("Invalid tolerance or probe limit")
    first, bounds = {}, {}
    visited = reads = 0
    for key, point in signatures:
        if visited == limit:
            return {
                "status": "pending",
                "keys_examined": visited,
                "response_reads": reads,
            }
        visited += 1
        if key not in first:
            first[key] = point
            continue
        if key not in bounds:
            initial = (response(first[key]), first[key])
            bounds[key] = (initial, initial)
            reads += 1
        value = (response(point), point)
        reads += 1
        low, high = bounds[key]
        low, high = min(low, value), max(high, value)
        if (high[0] - low[0]) / 2 > tolerance:
            return {
                "status": "certified_reject",
                "keys_examined": visited,
                "response_reads": reads,
                "witness": [list(low[1]), list(high[1])],
                "responses": [float(low[0]), float(high[0])],
            }
        bounds[key] = (low, high)
    return {"status": "inconclusive", "keys_examined": visited, "response_reads": reads}


def _basin(root: Path) -> dict:
    events = _registered(archived.INPUTS / "train.json", archived.TRAIN)["train"][
        archived.BASIN
    ]
    events = {r["trajectory_id"]: r for r in events}
    rankings = _registered(
        archived.BASIN_ROOT / "rankings.json", archived.BASIN_RANKINGS
    )
    summaries = []
    for fold, digest in enumerate(rankings["rankings"]):
        folder = archived.BASIN_ROOT / f"fold-{fold}"
        rank = _registered(folder / "ranking.json", digest)
        plan = _registered(folder / "plan.json", rank["plan"])
        fit = plan["training"]
        archived._valid_ids(fit, [plan["held"]], 5, 1)
        rows = archived.dry_intervals([events[e] for e in fit])
        runs = []
        for tolerance in TOLERANCES:
            # Omit near-crest and zero heads for which the integral is undefined.
            usable = [r for r in rows if min(r["heads"]) > tolerance]
            ordered = head_order(usable)
            for family, (_, power) in archived.BASIN_FORMS.items():
                full = archived.dry_check(rows, power, tolerance)
                native = basin_screen(usable, power, tolerance)
                fast = basin_screen(ordered, power, tolerance)
                probe = basin_screen(ordered, power, tolerance, limit=2)
                if (
                    full["status"] != fast["status"]
                    or native["status"] != fast["status"]
                ):
                    raise AssertionError(
                        "Incremental and exhaustive certificates differ"
                    )
                if fast["status"] == "inconclusive" and any(
                    fast[k] != full[k] for k in ("k_min", "k_max")
                ):
                    raise AssertionError("Remaining coefficient range differs")
                runs.append(
                    {
                        "family": family,
                        "tolerance": tolerance,
                        "exhaustive": full["intervals"],
                        "short_circuit": fast,
                        "chronological": native["intervals_evaluated"],
                        "two_probes": probe,
                    }
                )
        rec = sealed_write(
            root / f"basin-fold{fold}.json",
            {
                "fit_ids": fit,
                "plan": plan["artifact_sha256"],
                "isolated_dry_intervals": len(rows),
                "runs": runs,
            },
        )
        summaries.append(rec)
    cases = [case for s in summaries for case in s["runs"]]
    return {
        "receipts": [s["artifact_sha256"] for s in summaries],
        "decisions_verified": len(cases),
        "rejected": sum(
            c["short_circuit"]["status"] == "certified_reject" for c in cases
        ),
        "certified_with_two": sum(
            c["two_probes"]["status"] == "certified_reject" for c in cases
        ),
        "intervals_exhaustive": sum(c["exhaustive"] for c in cases),
        "intervals_chronological": sum(c["chronological"] for c in cases),
        "intervals_ordered": sum(
            c["short_circuit"]["intervals_evaluated"] for c in cases
        ),
    }


def _t2_panel(
    packet: dict, expected: dict, *, extra: tuple[str, ...], measured: bool
) -> dict:
    rows = _rows(packet["train_rows"], "train")
    schedules = None
    if not measured:
        schedules, _ = t2._schedules(
            packet["graph"], extra, rows, packet["interpolation"]
        )

    def signatures():
        for t in range(max(len(row.time) for row in rows)):
            for i, row in enumerate(rows):
                if t >= len(row.time):
                    continue
                key = (row.targets["I"][t],) if measured else (schedules[i][t],)
                if extra:
                    key = (*key, *(row.auxiliaries[n][t] for n in extra))
                yield key, (i, t)

    def response(point):
        i, j = point
        return Fraction(rows[i].targets["U"][j]) - Fraction(
            rows[i].auxiliaries["Uii"][j]
        )

    source_key = "+".join(("I_act", *extra))
    reference = (
        expected["measured_candidates"]["I"]
        if measured
        else expected["hidden_candidates"][source_key]
    )
    out = equality_screen(signatures(), response, t2.SLACK)
    check = "inconclusive" if reference["eligible"] else "certified_reject"
    if out["status"] != check:
        raise AssertionError("Incremental and exhaustive disposal certificates differ")
    if "witness" in out:
        out["witness"] = [
            [rows[i].trajectory_id, rows[i].time[t]] for i, t in out["witness"]
        ]
    return {
        "family": "instantaneous_I_control" if measured else source_key,
        **out,
        "rows": sum(len(row.time) for row in rows),
    }


def run(root: Path) -> dict:
    """Compare ordered certificates to frozen training screens and write receipts."""
    with _lock(root):
        plan = _registered(
            archived.disposal.DEFAULT / "plan.json", archived.DISPOSAL_PLAN
        )
        receipts, decisions = [], []
        for p in plan["panels"]:
            packet = _registered(
                archived.disposal.SOURCE / "packets" / f"{p['packet_id']}.json",
                p["packet"],
            )
            reference = _registered(
                archived.disposal.DEFAULT / "screens" / f"{p['panel_id']}.json",
                p["screen"],
            )
            if (
                reference["packet"] != p["packet"]
                or p["fit_ids"] != reference["fit_ids"]
            ):
                raise ValueError("Training screen or fitting split identity differs")
            results = [
                _t2_panel(packet, reference["screen"], extra=e, measured=m)
                for e, m in (((), False), (("Gt",), False), ((), True))
            ]
            rec = sealed_write(
                root / f"{p['panel_id']}.json",
                {
                    "packet": p["packet"],
                    "original_screen": p["screen"],
                    "runs": results,
                },
            )
            decisions.extend(results)
            receipts.append(rec["artifact_sha256"])
        actual = [d for d in decisions if d["family"] != "instantaneous_I_control"]
        controls = [d for d in decisions if d["family"] == "instantaneous_I_control"]
        return sealed_write(
            root / "summary.json",
            {
                "protocol": "incremental-family-screen-1",
                "code": {
                    p.name: file_hash(p)
                    for p in map(Path, (__file__, t2.__file__, archived.__file__))
                },
                "basin": _basin(root),
                "t2": {
                    "receipts": receipts,
                    "actual_families": len(actual),
                    "rejected": sum(d["status"] == "certified_reject" for d in actual),
                    "signature_visits": sum(d["keys_examined"] for d in actual),
                    "rows_exhaustive": sum(d["rows"] for d in actual),
                    "response_reads": sum(d["response_reads"] for d in actual),
                    "controls_rejected": sum(
                        d["status"] == "certified_reject" for d in controls
                    ),
                    "control_rows_exhaustive": sum(d["rows"] for d in controls),
                    "control_signature_visits": sum(
                        d["keys_examined"] for d in controls
                    ),
                    "control_response_reads": sum(
                        d["response_reads"] for d in controls
                    ),
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    print(run(parser.parse_args().root)["artifact_sha256"])
