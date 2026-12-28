"""Read only the registered comparison, verified controls and follow-up receipts."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids

from . import archive, decision, grid_study, worlds

HERE = Path(__file__).parent


def release() -> dict[str, str]:
    pins = {}
    for row in (HERE / "release.env").read_text().splitlines():
        if row and not row.startswith("#"):
            if not re.fullmatch("[A-Z]+=[0-9a-f]{64}", row):
                raise ValueError("Invalid release identity")
            label, pin = row.split("=")
            if label in pins:
                raise ValueError("Duplicate release key")
            pins[label] = pin
    return pins


def _curves(d: dict, times: list[np.ndarray], c: dict, audits: dict) -> list:
    """Check all displayed traces against the signed RMS summary before rounding."""
    sample = d["sampling"]
    ip, ix = sample["pilot"], sample["complete"]
    _, traces = archive.assessment_data(d, audits, "refined", ix)
    grid = c["panels"]["grid"]["refined"]
    data = np.array(next(iter(audits.values()))["observations"][c["sensor"]])
    obs = data[ix]
    z = traces["proposed"]
    rival = traces[grid["nearest_rival"]][ix]
    curves = {
        "sensor": obs,
        "pilot": decision.calibrate(z[ip], data[ip], z[ix]).prediction,
        "best": decision.calibrate(z[ix], obs, z[ix]).prediction,
        "rival": decision.calibrate(rival, obs, rival).prediction,
    }
    ref = grid["normalized_rms"]
    checks = (grid["transfer_rms"][0], ref["proposed"], ref[grid["nearest_rival"]])
    for key, expected in zip(("pilot", "best", "rival"), checks, strict=True):
        actual = float(np.sqrt(np.mean((curves[key] - obs) ** 2)) / c["unit"])
        if not math.isclose(actual, expected, abs_tol=2e-10):
            raise ValueError("Chart disagrees with checked summary")
    starts = dict(
        zip(map(int, np.cumsum([0, *d["lengths"][:-1]])), d["events"], strict=True)
    )
    positions = set(sample["assessment"]["2"]["indices"])
    offset = 0
    events = []
    for clock in times:
        step = slice(offset, offset + len(clock))
        ids_on_clock = ix[step]
        if ids_on_clock != list(range(ix[offset], ix[offset] + len(clock))):
            raise ValueError("Invalid clock order")
        events.append(
            {
                "name": starts[ix[offset]],
                "time": np.round(clock, 10).tolist(),
                "sampled": [k for k, i in enumerate(ids_on_clock) if i in positions],
                **{name: v[step].tolist() for name, v in curves.items()},
            }
        )
        offset += len(clock)
    if offset != len(ix) or sum(len(e["sampled"]) for e in events) != len(positions):
        raise ValueError("Missing chart positions")
    return sorted(events, key=lambda x: x["name"])


def _fit(source: Path, case: str, design: dict) -> dict:
    reports = {
        pin: ids.read(
            source / "training/cases" / mode / case / "interpretation.json", pin
        )
        for mode, pin in design["pins"].items()
    }
    report = reports[design["pins"]["hybrid"]]
    model = report["models"][report["mapping"][report["primary"]]["forecast"]]
    item = {
        "quotes": [v["quote"] for v in report["reading"].values()],
        "time": report["time_divisor"],
        "aliases": report["aliases"],
        "grade": model["mathematical_grade"],
        "equations": model["equations"],
        "actor": None,
        "alt": [],
    }
    if design.get("claim"):
        item["actor"] = design["models"][design["proposed"]]["actor"]
        for key in design["competing"]:
            record = design["models"][key]
            tag = record["records"][0]
            alt = reports[tag["interpretation"]]
            item["alt"].append(
                {
                    "equations": alt["models"][tag["key"]]["equations"],
                    "actor": record["actor"],
                    "time": alt["time_divisor"],
                    "aliases": alt["aliases"],
                }
            )
    return item


def _costs(root: Path, case: str, pins: dict) -> dict:
    folder = root / "planning/cases" / case
    pred = ids.read(folder / "prediction.json", pins["projection"])
    vertices = [
        ids.read(folder / (name + ".json"), tag)
        for name, tag in sorted(pred["vertices"].items())
    ]
    cv = ids.read(root / "replay/cases" / case / "coverage.json", pins["grid"])
    b = ids.read(root / "replay/cases" / case / "budget/summary.json", pins["costs"])
    bound = b["panels"]["2"]["conditional"]
    if bound["first_possible"] != bound["first_sufficient"]:
        raise ValueError("Do not call an open bracket a minimum")
    return {
        "min": bound["first_sufficient"],
        "detail": b["panels"],
        "previous": b["fresh"],
        "extra": b["outside_interval"],
        "mc": b["integration"],
        "without_shape": cv["needed_without_regularities"],
        "if_cap": (cv["first_if_external_bound_known"] or {}).get("measured"),
        "rejected_subset": cv["first_unconditional_failure"],
        "peak": cv["recalibrated"],
        "planned": pred["adequate"],
        "conditional": vertices,
    }


def _controls(folder: Path, pin: str) -> dict:
    manifest = ids.read(folder / "manifest.json", pin)
    out = {
        k: ids.read(folder / (k + ".json"), v)["outcome"]
        for k, v in manifest["controls"].items()
    }
    row = out["relay"]
    # The two experiments in this worked example distinguish different rivals.
    ia, ib = row["per_pair_information"]
    pairs = row["cost"]["sufficient_cost"] // 2
    curves = []
    for total in (pairs - 1, pairs):
        powers = [
            worlds.three_power(
                np.diag([n * ia, (total - n) * ib]),
                np.array(row["prior"]),
                row["posterior_threshold"],
            )
            for n in range(total + 1)
        ]
        curves.append({"total": total, "powers": powers})
    if not (
        math.isclose(max(curves[0]["powers"]), row["best_failing"]["power"])
        and math.isclose(
            max(curves[1]["powers"]), max(p["power"] for p in row["passing"])
        )
    ):
        raise ValueError("Control disagrees with the checked minimum")
    return out | {"allocations": curves}


def assemble(source: Path, root: Path) -> dict:
    """Historical seals bind the explanatory prose to the actual comparison."""
    archive.disjoint(source, root)
    pins = release()
    dest = root / "replay"
    cover = ids.read(dest / "coverage.json", pins["COVERAGE"])
    budget = ids.read(dest / "budgets.json", pins["BUDGETS"])
    planned = ids.read(root / "planning/predictions.json", pins["PREDICTIVE"])
    if (
        planned["roster"] != pins["PILOTS"]
        or budget["assessment"] != pins["RESULTS"]
        or cover["assessment"] != pins["RESULTS"]
    ):
        raise ValueError("Planning and assessment release differ")
    cases = []
    for case, system, r, d, details in grid_study.records(
        source, dest, pins["RESULTS"]
    ):
        row = {"system": system, "status": r["status"], "fit": _fit(source, case, d)}
        cases.append(row)
        if details:
            times, c, audits, sims = details
            costs = _costs(
                root,
                case,
                {
                    "projection": planned["cases"][case],
                    "grid": cover["cases"][case],
                    "costs": budget["cases"][case],
                },
            )
            row.update(
                sensor=c["sensor"],
                unit=c["unit"],
                pilot_n=c["pilot_n"],
                panels=c["panels"],
                study=r["first_grid"],
                trials={str(k): v for k, v in sorted(sims.items())},
                costs=costs,
                events=_curves(d, times, c, audits),
            )
    if set(budget["cases"]) != set(cover["cases"]) or len(cases) != len(
        budget["cases"]
    ):
        raise ValueError("Unmatched comparison rosters")
    cases.sort(key=lambda c: c["system"])
    return {
        "pins": pins,
        "cases": cases,
        "controls": _controls(root / "controls", pins["CONTROLS"]),
    }


def table(data: dict) -> str:
    out = io.StringIO()
    names = [
        "system",
        "mathematical_role",
        "link_status",
        "channel",
        "unit_pilot_sd",
        "panel_status",
        "panel_proposed_rmse_in_sd",
        "panel_rival_rmse_in_sd",
        "panel_rival",
        "grid_status",
        "grid_proposed_rmse_in_sd",
        "grid_rival_rmse_in_sd",
        "grid_rival",
        "grid_pilot_transfer_rmse_in_sd",
        "pilot_only_grid_repeats",
        "retrospective_min_repeats",
        "raw_readings_including_pilot",
        "outside_mass_min_lower",
        "outside_mass_min_upper",
        "causal_role",
    ]
    out_rows = csv.DictWriter(out, fieldnames=names, lineterminator="\n")
    out_rows.writeheader()
    for item in data["cases"]:
        info = {
            "system": item["system"],
            "link_status": item["status"],
            "mathematical_role": item["fit"]["grade"],
            "causal_role": "not_assessed",
        }
        if item["status"] == "linked":
            cost = item["costs"]
            for tag, label in (("2", "panel"), ("grid", "grid")):
                row = item["panels"][tag]["refined"]
                nearest = row["nearest_rival"]
                info[label + "_status"] = row["status"]
                info[label + "_proposed_rmse_in_sd"] = row["normalized_rms"]["proposed"]
                info[label + "_rival_rmse_in_sd"] = row["normalized_rms"][nearest]
                info[label + "_rival"] = nearest
            r = cost["min"]
            info.update(
                channel=item["sensor"],
                unit_pilot_sd=item["unit"],
                grid_pilot_transfer_rmse_in_sd=item["panels"]["grid"]["refined"][
                    "transfer_rms"
                ][0],
                pilot_only_grid_repeats=min(cost["planned"]["nominal"], default=None),
                retrospective_min_repeats=r,
                raw_readings_including_pilot=(
                    item["pilot_n"] + item["panels"]["2"]["refined"]["positions"] * r
                    if r
                    else None
                ),
                outside_mass_min_lower=cost["extra"][0],
                outside_mass_min_upper=cost["extra"][1],
            )
        # Prevent text that resembles a spreadsheet formula from executing.
        out_rows.writerow(
            {
                k: "'" + v
                if isinstance(v, str) and v.lstrip().startswith(("=", "@", "+", "-"))
                else v
                for k, v in info.items()
            }
        )
    return out.getvalue()


def render(data: dict) -> str:
    """No evaluation of model strings. Render them using text nodes only."""
    template = (HERE / "report.html").read_text()
    blob = json.dumps(
        data, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    for key, value in (
        ("STYLE", (HERE / "report.css").read_text()),
        ("APP", (HERE / "report.js").read_text()),
        ("DATA", blob),
    ):
        token = "<!--" + key + "-->"
        if template.count(token) != 1:
            raise ValueError("Invalid report template")
        template = template.replace(token, value)
    return template


def publish(root: Path, files: dict[str, str | bytes], verify: bool):
    """Deterministic replay with immutable output after first publication."""
    if root.is_symlink():
        raise ValueError("Expected a regular directory")
    root.mkdir(parents=True, exist_ok=True)
    for filename, body in files.items():
        path = root / filename
        if path.is_symlink():
            raise ValueError("Unexpected report link")
        content = body.encode() if isinstance(body, str) else body
        if verify or path.exists():
            if path.read_bytes() != content:
                raise ValueError(
                    f"Changed report file {filename}. Use a new directory."
                )
        else:
            with path.open("xb") as handle:
                handle.write(content)


def main():
    from . import figure

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "root", "dest"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    archive.disjoint(args.source, args.dest)
    data = assemble(args.source, args.root)
    publish(
        args.dest,
        {
            "REPORT.html": render(data),
            "SUMMARY.csv": table(data),
            "EVIDENCE.png": figure.render(data),
        },
        args.verify,
    )
    print(ids.sha(args.dest / "REPORT.html"))


if __name__ == "__main__":
    main()
