"""Report the three predeclared family trials without changing any selections."""

from __future__ import annotations

import argparse
import base64
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.shape_screen import audit
from scripts.shape_screen.review import summary

from . import arity, blind, exchange, joint, positive, review, run, search


def paired(rows: dict, trial: str, baseline: str) -> dict:
    """Compare with the specified baseline on the same recipients at both meshes."""
    by_panel = defaultdict(list)
    changes = {}
    for tag, row in rows.items():
        left, right = (row["arms"][arm] for arm in (trial, baseline))
        if not all(
            isfinite(s[k]) and s[k] >= 0
            for s in (left, right)
            for k in ("nmse", "nmse16")
        ):
            raise ValueError("Invalid score")
        gain, fine = (right[k] - left[k] for k in ("nmse", "nmse16"))
        changes[tag] = (gain, fine)
        by_panel[row["panel"]].append(gain)
    gains = [g for g, _ in changes.values()]
    if not gains:
        raise ValueError("Empty comparison")
    return {
        "trial": trial,
        "baseline": baseline,
        "better": [k for k, (g, _) in changes.items() if g > exchange.TOL],
        "worse": [k for k, (g, _) in changes.items() if g < -exchange.TOL],
        "tied": sum(abs(g) <= exchange.TOL for g in gains),
        "gain": fmean(gains),
        "panel_gain": fmean(fmean(v) for v in by_panel.values()),
        "mesh_sensitive": [
            k
            for k, (g, fine) in changes.items()
            if max(abs(g), abs(fine)) > exchange.TOL
            and min(g, fine) <= 0 <= max(g, fine)
        ],
    }


def _average(rows: dict, arm: str) -> dict:
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["panel"]].append(row["arms"][arm]["nmse"])
    stats = [r["arms"][arm] for r in rows.values()]
    return {
        "nmse": fmean(r["nmse"] for r in stats),
        "panel_nmse": fmean(fmean(v) for v in groups.values()),
        **{
            k: sum(r[k] for r in stats)
            for k in ("screened", "solves", "calls", "unknown_calls")
        },
    }


def contrasts(rows: dict) -> dict:
    """Separate the expansion decision from improvements made by the starter search."""
    for row in rows.values():
        arm = "proposed" if row["action"] == "ask" else "small"
        row["arms"]["on_request"] = row["arms"][arm]
    return {
        "rows": rows,
        "means": {
            arm: _average(rows, arm) for arm in next(iter(rows.values()))["arms"]
        },
        "comparisons": [
            paired(rows, trial, baseline)
            for trial, baseline in (
                ("proposed", "small"),
                ("proposed", "three_shapes"),
                ("proposed", "arity"),
                ("combined", "wide"),
                ("on_request", "proposed"),
                ("on_request", "small"),
            )
        ],
    }


def scalar(source: Path, output: Path, screen: dict) -> dict:
    """Check the donor matrix, original policy scores and shorter-equation controls."""
    verified = review.collect(source, generated=True)
    cross, xc = summary(output, "exchange")
    sub, ac = summary(output, "arity")
    shorter, rc = summary(source, "shorter/generated")
    original = verified["receipts"]["generated"]
    labels = verified["labels"]
    if (
        {xc["source"], ac["source"], rc["source"], shorter["source"]} != {original}
        or xc["requests"] != verified["proposals"]
        or xc["tolerance"] != exchange.TOL
        or set(labels) != set(cross["tasks"])
        or set(labels) != set(sub["tasks"])
        or set(labels) != set(shorter["cases"])
        or sealed_read(output / "exchange/plan.json")["code"] != exchange._identity()
        or sealed_read(output / "arity/plan.json")["code"] != arity._identity()
    ):
        raise ValueError("Unmatched scalar studies")
    rows = {}
    table = {}
    for tag, record in labels.items():
        own = record["scores"]
        group = record["panel"]
        donor = cross["tasks"][tag]
        fixed = sub["tasks"][tag]
        idea = verified["proposals"][tag]
        if (
            group != donor["panel"]
            or group != fixed["panel"]
            or donor["donors"][tag]["nmse"] != own["proposed"]["nmse"]
            or fixed["forms"] != arity.substitutes(idea["forms"])
        ):
            raise ValueError("Changed recipients or diagonal")
        table[tag] = {k: cell["nmse"] for k, cell in donor["donors"].items()}
        prefix = shorter["cases"][tag]
        checks = {}
        for arm in search.GENERATED:
            terms, result = own[arm]["terms"], prefix[arm]
            if len(fixed[arm]["terms"]) != len(terms) or (
                (not terms and result["status"] != "no addition")
                or (
                    terms
                    and (
                        result["term"] != terms[-1]
                        or result["extension_train"] != own[arm]["nmse"]
                    )
                )
            ):
                raise ValueError("Changed shorter model")
            checks[arm] = {
                "retained": terms,
                "probe": fixed[arm],
                "refit": result,
                "decisions": [
                    {k: q[k] for k in ("choice", "status", "reasons")}
                    for q in own[arm]["visits"]
                ],
            }
        active = screen["tasks"][record["name"]]
        if active["action"] == "ask" and active["locations"] != [record["output"]]:
            raise ValueError("Expansion request targets a different equation")
        cols = ("nmse", "nmse16", "screened", "solves", "calls", "unknown_calls")
        rows[tag] = {
            "panel": group,
            "task": record["name"],
            "output": record["output"],
            "action": active["action"],
            "locations": active["locations"],
            "idea": idea,
            "substitutes": fixed["forms"],
            "checks": checks,
            "arms": {
                arm: {k: data[k] for k in cols}
                for arm, data in (own | {"arity": fixed["metrics"]}).items()
            },
        }
    check = exchange.comparison(table, {k: v["panel"] for k, v in rows.items()})
    if check != cross["comparison"]:
        raise ValueError("Inconsistent donor scores")
    return contrasts(rows) | {
        "matrix": table,
        "exchange": check,
        "panels": verified["panels"],
        "nomination": verified["nominations"],
        "receipts": [
            *verified["receipts"].values(),
            *(r["artifact_sha256"] for r in (cross, sub, shorter)),
        ],
    }


def simulated(source: Path) -> dict:
    """Keep all simulated schedules and alternatives separate from benchmark scores."""
    fixed, config = summary(source, "known")
    info, _ = summary(source, "blind", "index")
    tests, plan = summary(source, "blind/fits")
    ideas = run.suggestions(source / "blind", info)
    if (
        plan["index"] != info["artifact_sha256"]
        or tests["donors"] != ideas
        or plan["sources"] != ideas
        or sealed_read(source / "blind/fits/plan.json")["code"] != blind._code()
        or config["family_list"] != list(positive.SUPPLIED)
        or set(tests["cases"]) != set(fixed["cases"])
        or set(tests["cases"]) != set(info["tasks"])
    ):
        raise ValueError("Mismatched blind comparison")
    rows = {}
    for name, record in tests["cases"].items():
        label = info["tasks"][name]["label"]
        if set(record) != set(ideas) or [k for k, r in record.items() if r["own"]] != [
            label
        ]:
            raise ValueError("Incomplete blind exchange")
        rows[name] = {
            "label": label,
            "idea": ideas[label],
            "controls": fixed["cases"][name],
            "matrix": record,
        }
    return {
        "rows": rows,
        "receipts": [r["artifact_sha256"] for r in (fixed, info, tests)],
    }


def _single(arm: dict, response: list) -> dict:
    """Read the last accepted rollout and expose remaining intervention changes."""
    if not arm:
        return {"status": "no trial"}
    result = {
        "binding": arm["binding"],
        "nmse": arm["loss"],
        "status": "passed" if arm["passed"] else "rejected",
        "attempts": [v["status"] for v in arm["attempts"]],
    }
    if arm["passed"]:
        if len(response) != 1 or abs(response[0]["nmse"] - arm["loss"]) > 1e-9:
            raise ValueError("Missing or mismatched response replay")
        result["protected"] = [p for p in response[0]["pairs"] if p["mandatory"]]
    return result


def coupled(screen_root: Path, screen: dict, scalar_tags: set[str]) -> dict:
    """Compare only the same preselected locations. Preserve every skip reason."""
    parents, _ = summary(screen_root, "source", "parents")
    trials, tc = summary(screen_root, "locations")
    proposals = audit.suggestions(screen_root / "extra", screen, parents)
    requests = {k for k, v in screen["tasks"].items() if v["action"] == "ask"}
    if (
        tc["screen"] != screen["artifact_sha256"]
        or requests - scalar_tags != set(proposals)
        or scalar_tags.intersection(proposals)
    ):
        raise ValueError("Different set of nominated sites")
    rows = {}
    receipts = []
    for given, folders in (
        ({}, ("audit", "response", "protected", "tandem")),
        (
            proposals,
            ("proposed", "proposed-response", "proposed-protected", "proposed-pairs"),
        ),
    ):
        (tested, ac), (resp, rc), (one, oc), (two, pc) = (
            summary(screen_root, f) for f in folders
        )
        if (
            ac != {"checks": trials["artifact_sha256"], "proposals": given}
            or rc["audit"] != tested["artifact_sha256"]
            or oc != {"screen": screen["artifact_sha256"], "proposals": given}
            or pc["one"] != one["artifact_sha256"]
        ):
            raise ValueError("Mismatched response or safeguard experiments")
        receipts.extend(v["artifact_sha256"] for v in (tested, resp, one, two))
        for name, idea in proposals.items():
            site = idea["location"]
            case = tested["tasks"][name]
            parent = case.get("parent")
            entry = rows.setdefault(name, {"parent": parent, "idea": idea, "arms": {}})
            if (
                entry["parent"] != parent
                or site not in screen["tasks"][name]["locations"]
            ):
                raise ValueError("Different proposed equation or parent")
            first = one["tasks"][name]
            replays = resp["tasks"].get(name, {}).get("cases", [])
            for key in ("proposed",) if given else ("starter", "extra"):
                mode = "simple" if key == "starter" else key
                arm = case.get("sites", {}).get(site, {}).get(mode, {})
                delta = [
                    r["tests"][-1]
                    for r in replays
                    if r["location"] == site and r["family"] == mode
                ]
                entry["arms"][key] = {
                    "single": _single(arm, delta),
                    "protection": first["status"],
                    "constrained": first.get("sites", {}).get(site, {}).get(key),
                    "pair": two["tasks"].get(name, {}).get(site, {}).get(key),
                }
    return {"rows": rows, "receipts": receipts}


def coverage(ideas: list[dict]) -> dict:
    """Do not count unknown token consumption as free calls."""
    costs = [a["provider"].get("usage") for a in ideas]
    reported = [
        item.get("total_tokens") if isinstance(item, dict) else None for item in costs
    ]
    known = [n for n in reported if type(n) is int and n >= 0]
    return {
        "requests": len(ideas),
        "statuses": dict(Counter(a["provider"]["status"] for a in ideas)),
        "valid": sum(len(a["forms"]) for a in ideas),
        "usable": sum(bool(a["forms"]) for a in ideas),
        "tokens": sum(known),
        "unknown": len(ideas) - len(known),
    }


def unpack(item: dict) -> dict:
    """Distinguish failure to find a direction, rejected rollout and skipped check."""
    state = item["status"]
    if state != "checked":
        return {"status": state}
    one = item["one"]
    use_pair = one["index"] is None
    if use_pair != (item["two"] is not None):
        raise ValueError("Pair tried under a different rule")
    trial = item["two"] if use_pair else one
    result = {
        "status": "rejected" if trial["attempts"] else "no direction",
        "directions": one["directions"],
        "pairs": trial["examined"] if use_pair else 0,
        "outcomes": [r["status"] for r in trial["attempts"]],
    }
    if trial["selected"] is None:
        return result
    chosen = trial["attempts"][trial["selected"]]
    if (
        not chosen["preserved"]
        or chosen["status"] != "eligible for refit"
        or chosen["audit"]["nmse"] >= item["base"]
        or not chosen["protected"]
    ):
        raise ValueError("Unverified response change")
    return result | {
        "status": "pair" if use_pair else "single",
        "bindings": trial["best"]["bindings"] if use_pair else [one["binding"]],
        "nmse": chosen["audit"]["nmse"],
        "protected": chosen["protected"],
        "edits": ([chosen["first"]] if use_pair else []) + [chosen["change"]],
    }


def pooled(screen_root: Path, output: Path, targeted: dict) -> None:
    """Attach menu unions to their original isolated experiments."""
    index, _ = summary(screen_root, "extra", "index")
    for mode, prior in (("fixed", "tandem"), ("generated", "proposed-pairs")):
        batch, config = summary(output, "joint-" + mode)
        saved, _ = summary(screen_root, prior)
        if (
            config
            != {
                "batch": index["artifact_sha256"],
                "prior": saved["artifact_sha256"],
                "mode": mode,
            }
            or sealed_read(output / ("joint-" + mode) / "plan.json")["code"]
            != joint.identity()
            or set(batch["tasks"]) != set(targeted["rows"])
        ):
            raise ValueError("Wrong combined menu experiment")
        targeted["receipts"].append(batch["artifact_sha256"])
        for name, arms in batch["tasks"].items():
            row = targeted["rows"][name]
            menu = joint.menus(row["idea"]["forms"] if mode == "generated" else None)
            if {k: tuple(x["forms"]) for k, x in arms.items()} != menu:
                raise ValueError("Different menu")
            summary_row = row.setdefault("expanded", {})
            for arm, item in arms.items():
                if (
                    item["status"] == "checked"
                    and item["base"] != row["parent"]["nmse"]
                ):
                    raise ValueError("Mismatched pooled parent")
                summary_row[arm] = unpack(item)


def stopping(output: Path, targeted: dict) -> list[dict]:
    """Keep the exploratory comparison separate from the original stopping rule."""
    figures = []
    for mode in ("fixed", "generated"):
        folder = output / ("interventions-" + mode)
        original, _ = summary(output, "joint-" + mode)
        tested, plan = summary(output, "compete-" + mode)
        pictures, config = summary(folder, "")
        if (
            plan["prior"] != original["artifact_sha256"]
            or config["study"] != tested["artifact_sha256"]
            or set(tested["tasks"]) != set(original["tasks"])
        ):
            raise ValueError("Mismatch in stopping study")
        targeted["receipts"].extend(v["artifact_sha256"] for v in (tested, pictures))
        for name, arms in tested["tasks"].items():
            for key, case in arms.items():
                if "single_reduction" not in case:
                    continue
                choice = case["trial"]
                selected = choice["selected"]
                chosen = choice["attempts"][selected] if selected is not None else {}
                baseline = original["tasks"][name][key]
                first = baseline["one"]
                parent = baseline["base"]
                old = (
                    parent
                    if first["selected"] is None
                    else first["attempts"][first["selected"]]["audit"]["nmse"]
                )
                row = targeted["rows"][name]
                row.setdefault("stopping", {})[key] = {
                    "choice": case["choice"],
                    "single_gain": case["single_reduction"],
                    "paired_gain": case["paired_reduction"],
                    "pairs": case["two"]["examined"],
                    "base": parent,
                    "early": old,
                    "nmse": case["nmse"],
                    "attempts": [a["status"] for a in choice["attempts"]],
                    "protected": chosen.get("protected", []),
                    "edits": [chosen[k] for k in ("first", "change") if k in chosen],
                }
        for i, row in enumerate(pictures["cases"], 1):
            file = f"case-{i:02d}"
            replay = sealed_read(folder / (file + ".json"))
            if (
                row["figure"] != file + ".png"
                or replay["artifact_sha256"] != row["digest"]
            ):
                raise ValueError("Mismatched response figure")
            data = replay["data"]
            gains = data["models"]["Ranked pair"]["gain"]
            figures.append(
                {
                    "arm": row["arm"],
                    "task": row["task"],
                    "image": base64.b64encode(
                        (folder / row["figure"]).read_bytes()
                    ).decode("ascii"),
                    "better": sum(x > exchange.TOL for x in gains),
                    "worse": sum(x < -exchange.TOL for x in gains),
                    "events": len(gains),
                    "largest": data["events"][gains.index(max(gains))],
                    "share": max(gains) / sum(gains) if sum(gains) > 0 else None,
                }
            )
    return figures


def collect(source: Path, screen_root: Path, output: Path) -> dict:
    screen, sc = summary(screen_root, "suite")
    parents, _ = summary(screen_root, "source", "parents")
    index, _ = summary(source, "", "index")
    if (
        sc["parents"] != parents["artifact_sha256"]
        or set(screen["tasks"]) != set(index["tasks"])
        or any(
            t["public"] != screen["tasks"][name]["public"]
            for name, t in index["tasks"].items()
        )
    ):
        raise ValueError("Incompatible training packets")
    main = scalar(source, output, screen)
    control = simulated(source)
    targeted = coupled(screen_root, screen, {v["task"] for v in main["rows"].values()})
    pooled(screen_root, output, targeted)
    figures = stopping(output, targeted)
    series = {"scalar": main, "simulated": control, "coupled": targeted}
    return series | {
        "coverage": {
            k: coverage([q["idea"] for q in d["rows"].values()])
            for k, d in series.items()
        },
        "actions": dict(Counter(s["action"] for s in screen["tasks"].values())),
        "figures": figures,
        "screen": screen["artifact_sha256"],
    }


def render(data: dict) -> str:
    """Embed only the measured diagnostics, using escaped JSON even for bad slots."""
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return (
        Path(__file__)
        .with_name("trial.html")
        .read_text()
        .replace("__TRIAL_JSON__", raw.replace("<", r"\u003c"))
    )


def transfer(source: Path, output: Path, study: dict) -> dict:
    """Attach the separate repetitions only for the same frozen requests."""
    from . import information, replicate

    inputs = replicate._ideas(source / "blind")
    if inputs != {k: row["idea"] for k, row in study["simulated"]["rows"].items()}:
        raise ValueError("Different proposals in the schedule comparison")
    repetition = replicate.score(output / "replicate", source / "blind")
    observed = information.study(source, output / "information-controls")
    if set(observed["tasks"]) != set(study["scalar"]["rows"]):
        raise ValueError("Different measured outputs in the summary analysis")
    return {
        "cases": repetition["cases"],
        "draws": repetition["draws"],
        "observed": observed["tasks"],
        "receipts": [r["artifact_sha256"] for r in (repetition, observed)],
    }


def write(source: Path, screen: Path, output: Path, replications: bool = False) -> dict:
    out = output / "report"
    with _lock(out):
        data = collect(source, screen, output)
        if replications:
            data["transfer"] = transfer(source, output, data)
        code = {
            p.name: content_hash(p.read_text())
            for p in [Path(__file__), Path(__file__).with_name("trial.html")]
        }
        pin = locks.pin(out, {"results": content_hash(data)}, code)
        result = sealed_write(out / "summary.json", {"plan": pin, **data})
        (out / "REPORT.html").write_text(render(result))
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "screen", "output"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--replications", action="store_true")
    report = write(**vars(cli.parse_args()))
    print(report["coverage"], report["artifact_sha256"])
