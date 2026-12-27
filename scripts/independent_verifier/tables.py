"""Machine-readable decision and evidence tables. No display rounding in CSV."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from pathlib import Path

from . import outcomes, selection


def csv_text(rows: list[dict]) -> str:
    """Protect text copies from being treated as spreadsheet formulas."""
    if not rows:
        raise ValueError("Missing table")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: "'" + v
                if isinstance(v, str) and v.lstrip().startswith(("=", "+", "@", "-"))
                else v
                for k, v in row.items()
            }
        )
    return buf.getvalue()


def compare_slots(entry: dict, pub: dict, choice: dict) -> dict:
    """Audit support against the same decision tier and exact normalized losses."""
    figures = {
        "eligible": choice["pool"],
        "scored": choice["models"],
        "excluded": choice["dropped"],
        "near_best": choice["band"],
        "properties": choice["executable"],
        "incomplete_lines": " ".join(choice["incomplete"]),
    }
    for screen in selection.MODES:
        for outcome in ("supported", "unresolved", "conflicting", "bypass"):
            figures[f"{screen}_{outcome}"] = choice["modes"][screen]["pool"].get(
                outcome, 0
            )
    for view in outcomes.VIEWS:
        c = outcomes.view(choice, view)
        figures.update({f"{view}_{field}": val for field, val in c.items()})
    return entry | pub | figures


def slot(name: str, m: dict, row: dict, scope: dict) -> dict:
    verdict = m["cases"]["effects"]
    value = {
        "candidate": name,
        "train_nmse": m["loss"],
        "in_selection": name in scope["qualified"],
        "near_best": name in scope["band"],
        "conflicts": verdict["penalties"][0],
        "open_checks": verdict["penalties"][1],
        "uncertain_role": row["role"][name]["scope"],
        "ordered_path": row["role"][name]["ordered"],
    }
    for mode in selection.MODES:
        value[mode] = m["cases"][mode]["grade"]
    for view in outcomes.VIEWS:
        z = outcomes.view(row, view)
        for target in ("reference", "forecast", "original_science", "choice"):
            value[f"{view}_{target}"] = name == z[target]
    return value


def primary(s, scores: dict) -> dict:
    rows, models, observations = [], [], []
    for k, p in scores["rows"].items():
        code = {"system": s.names[k], "program": k}
        v = s.panel[k]
        rows.append(
            compare_slots(code, {"original": v["primary"], "previous": p["before"]}, p)
        )
        for name, m in v["models"].items():
            values = slot(name, m, p, v["selection"]["effects"]["declared"])
            review = s.labels[k].get(name, {}).get("review")
            meta = {
                "previous_review": review["verdict"] if review else "",
                "original": name == v["primary"],
                **outcomes.reading_grades(
                    s.earlier[k]["models"][name]["cases"]["effects"],
                    m["cases"]["effects"],
                    not p["incomplete"],
                ),
            }
            obs = p["behavior"][name]
            models.append(
                code
                | values
                | meta
                | {"agrees_on_all": obs["all_agree"]}
                | obs["tally"]
            )
            observations.extend(
                code | {"candidate": name} | e
                for e in s.behavior[k]["models"][name]["entries"]
            )
    return {
        "nine_systems": rows,
        "fixed_candidates": models,
        "training_contrasts": observations,
    }


def transfer_tables(s, summary: dict, graded: dict, fits: dict) -> dict:
    rows, slots = [], []
    for token, x in summary["rows"].items():
        g = graded[token]
        code = {
            "condition": x["name"],
            "packet": token,
            "program": g["code"],
            "group": x["condition"],
        }
        d = {k: v for k, v in s.design[token].items() if k not in {"name", "files"}}
        rows.append(compare_slots(code, d, x))
        for name, fit in fits[token].items():
            options = fit["option"]
            result = fit["result"]
            fields = {
                "candidate": name,
                "constructor": options["label"],
                "start": options["start"],
                "work": sum(
                    (result["work"] or {}).get(k, 0) for k in ("local", "rollout")
                ),
            }
            if name in g["models"]:
                fields.update(
                    slot(
                        name,
                        g["models"][name],
                        x,
                        g["selection"]["effects"]["declared"],
                    )
                )
            else:
                fields["exclusion"] = g["rejected"][name]["stage"]
                fields["reason"] = " | ".join(result["issues"])
            slots.append(code | fields)
    return {
        "conditions": rows,
        "fresh_candidates": slots,
        "renaming": summary["paired"],
    }


def controls(s) -> list[dict]:
    rows = []
    for c in s.controls:
        row = {
            k: c[k]
            for k in (
                "id",
                "pair",
                "property",
                "role",
                "expected",
                "admission",
                "reason",
            )
        }
        for m, j in c["methods"].items():
            row[m] = j["status"]
            row[m + "_basis"] = j["basis"]
        rows.append(row)
    return rows


def clauses(group: str, items: dict):
    """Expose each executable test, including its evidence strength and exceptions."""
    for key, values in items.items():
        for n, model in values["models"].items():
            passes = model["cases"]["effects"]["checks"]
            for i, t in enumerate(passes):
                row = {
                    "panel": group,
                    "key": key,
                    "slot": n,
                    "no": i,
                    "line": t.get("citation"),
                    "kind": t["kind"],
                    "role": t["role"],
                    "source": t["source"],
                    "target": t["target"],
                }
                for mode in ("routes", "effects", "analytic"):
                    check = model["cases"][mode]["checks"][i]
                    if any(
                        check[f] != t[f] for f in ("kind", "source", "target", "role")
                    ):
                        raise ValueError("Changed requirement in paired analysis")
                    row[mode] = check["status"]
                    row[mode + "_basis"] = check.get("basis", "formal")
                yield row


def exports(folder: Path, s, main: dict, transfer: dict, graded: dict, fits: dict):
    folder.mkdir(exist_ok=True, parents=True)
    tables = primary(s, main) | transfer_tables(s, transfer, graded, fits)
    tables["controls"] = controls(s)
    tables["requirements"] = [*clauses("archived", s.panel), *clauses("fresh", graded)]
    for name, table in tables.items():
        path = folder / (name + ".csv")
        value = csv_text(table)
        tmp = path.with_suffix(".part")
        tmp.write_text(value)
        tmp.replace(path)
    return {name: len(table) for name, table in tables.items()}


def mapping(specs: dict) -> dict:
    bullets = [b for r in specs.values() for b in r["bullets"].values()]
    return {
        "programs": len(specs),
        "wording": dict(Counter(t["coverage"] for t in specs.values())),
        "bullets": len(bullets),
        "expressed": sum(bool(b["answer"]["items"]) for b in bullets),
        "properties": dict(
            Counter(i["role"] for b in bullets for i in b["answer"]["items"])
        ),
        "match": dict(
            Counter(it["mapping"] for b in bullets for it in b["basis"].values())
        ),
    }


def json_text(obj) -> str:
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        + "\n"
    )
