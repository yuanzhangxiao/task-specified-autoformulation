"""Publish an offline review and draw-by-draw checks from sealed results."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import challenge_score, placement_score, review_score, selection, tally

PAGE = Path(__file__).with_name("viewer.html")


def safe_json(obj: object) -> str:
    """JSON stored as inert text. Prevent HTML end tags even inside quoted answers."""
    return (
        json.dumps(obj, separators=(",", ":"), allow_nan=False)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def html(book: dict, plots: dict) -> str:
    """Keep precise metrics while shortening traces for display only."""
    template = PAGE.read_text()
    if template.count("__EXPERIMENT_DATA__") != 1:
        raise ValueError("Invalid report template")

    def compact(tree):
        if isinstance(tree, dict):
            return {k: compact(v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [compact(x) for x in tree]
        return float(f"{tree:.10g}") if isinstance(tree, float) else tree

    cases = {}
    for k, item in book["panels"].items():
        scores = json.loads(safe_json(item["scores"]))
        for split in scores.values():
            for items in split["contrasts"].values():
                for row in items.values():
                    row.pop("averages")
        cases[k] = item | {"scores": scores}
    return template.replace(
        "__EXPERIMENT_DATA__",
        safe_json(book | {"panels": cases, "plots": compact(plots)}),
    )


def common(k: str, case: dict, rival: str, split: str, phase: str):
    role = case["role"]
    return {
        "comparison_id": k,
        "question": case["questions"][rival],
        "case": case["name"],
        "panel": case["panel"],
        "source": "earlier" if case["extra"] else "frozen",
        "driver": role["driver"],
        "recipient": role["recipient"],
        "quantity": role["quantity"],
        "sign": role["sign"],
        "unit": case["unit"],
        "training_sd": case["sd"],
        "rival": rival,
        "phase": phase,
        "split": split,
    }


def detail(item: dict):
    test = item.get("test", {})
    loc = item.get("location", {})
    return {
        "cue": test.get("cue"),
        "priority": test.get("event"),
        "window": test.get("window"),
        "statistic": test.get("statistic"),
        "id": item.get("event"),
        "start": loc.get("start"),
        "stop": loc.get("stop"),
        "issue": item["issue"],
        **{
            k: item.get(k)
            for k in (
                "single",
                "rival",
                "observed",
                "gap",
                "guard",
                "actual",
                "error_single",
                "error_rival",
                "status",
                "disjoint",
            )
        },
        **{
            f"at_{s}": x
            for s, x in zip(
                ("01", "05", "10"), item.get("sensitivity", (None,) * 3), strict=True
            )
        },
    }


def tables(book: dict):
    """Export selected tests and raw trial counts separately. No free text in CSV."""
    choices = []
    trials = []
    for key, case in book["panels"].items():
        for split, record in case["scores"].items():
            for phase in selection.PHASES:
                for rival, item in record["contrasts"][phase].items():
                    tags = common(key, case, rival, split, phase)
                    tags["alternative"] = tags.pop("rival")
                    tags["single_nmse"] = record["models"][phase]["single"]["nmse"]
                    tags["rival_nmse"] = record["models"][phase][rival]["nmse"]
                    tags["practical_order"] = item["all_targets"]["practical"]
                    tags["recipient_order"] = item["recipient"]["practical"]
                    rows = dict(item["choices"])
                    if phase == "fitted" and rival in case["sensitivity"]:
                        rows.update(
                            {
                                "stable_" + p: r
                                for p, r in case["replay"][split][rival].items()
                            }
                        )
                    for policy, selected in rows.items():
                        choices.append(tags | {"policy": policy} | detail(selected))
                    for mode, draws in item["trials"].items():
                        answers = book["questions"][tags["question"]]["attempts"][mode]
                        for raw, test in zip(answers, draws, strict=True):
                            iso = raw["isolated"]
                            trials.append(
                                tags
                                | {
                                    "mode": mode,
                                    "seed": raw["seed"],
                                    "single_label": "AB"[raw["side"]],
                                    "format": raw["status"],
                                    "receipt": raw["receipt"],
                                    **{
                                        k: raw["answer"].get(k)
                                        for k in ("wave", "amplitude", "read_at")
                                    },
                                    "isolated_claim": iso.get("predicted"),
                                    "isolated_actual": iso.get("actual"),
                                    "isolated_verdict": iso["verdict"],
                                    "field_claim": iso.get("field"),
                                    "field_verdict": test["verdict"],
                                }
                                | detail(test)
                            )
    return choices, trials


def csv_file(rows: list) -> str:
    """Prevent spreadsheet evaluation if a public name begins with an operator."""

    def cell(x):
        if isinstance(x, str) and x.lstrip().startswith(("=", "-", "+", "@")):
            return "'" + x
        return x

    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: cell(v) for k, v in row.items()})
    return out.getvalue()


def proposed(data: dict, book: dict):
    """Each application has a prompt ID so repeated uses can be identified."""
    for k, qid in data["mapping"].items():
        row = data["results"][k]
        for r in data["prompts"][qid]:
            parsed = r["check"]
            tag = parsed.get("tag")
            measured = row["pairs"].get(tag, {})
            orientation = {
                "left": "B" if parsed.get("reverse") else "A",
                "right": "A" if parsed.get("reverse") else "B",
            }
            result = {
                "route": k,
                "case": book["panels"][k]["name"],
                "question": qid,
                "mode": r["mode"],
                "seed": r["seed"],
                "format": r["status"],
                "family_check": parsed["status"],
                "pair": tag,
                "A": ",".join(parsed.get("A", [])),
                "B": ",".join(parsed.get("B", [])),
            }
            if "source_mode" in r:
                result["initial_mode"] = r["source_mode"]
                result["field_changes"] = str(sorted(r.get("changes", {})))
            for name in ("A", "B"):
                for prop in ("onset", "doubling", "after"):
                    result[name + "_" + prop] = r["pair"].get(name, {}).get(prop)
            for split in ("train", "val"):
                item = measured.get(split, {})
                for attr in (
                    "id",
                    "observed",
                    "higher",
                    "separation",
                    "match",
                    "issue",
                ):
                    x = item.get(attr)
                    result[split + "_" + attr] = (
                        orientation.get(x, x) if attr in ("match", "higher") else x
                    )
                rank = measured.get("all_targets", {}).get(split, {}).get("practical")
                result[split + "_all_outputs"] = orientation.get(rank, rank)
            yield result


def with_reviews(h: dict, updates: dict) -> dict:
    """Join only a verified revision of the same graph and initial requests."""
    if (
        updates["mapping"] != h["mapping"]
        or updates["results"].keys() != h["results"].keys()
        or updates["counts"] != review_score.aggregate(updates)
    ):
        raise ValueError("Different clarification cohort")
    counts = {
        group: items | updates["counts"][group] for group, items in h["counts"].items()
    }
    results = {}
    for k, base in h["results"].items():
        changed = updates["results"][k]
        if base["metrics"] != changed["metrics"] or base["extra"] != changed["extra"]:
            raise ValueError("Different forecasts")
        for tag, item in changed["pairs"].items():
            if base["pairs"].get(tag, item) != item:
                raise ValueError("Changed pair measurement")
        results[k] = base | {"pairs": base["pairs"] | changed["pairs"]}
    prompts = {tag: list(rows) for tag, rows in h["prompts"].items()}
    for mode in ("review", "feedback", "minimum"):
        for tag, rows in review_score.cases(updates["prompts"], mode).items():
            original = {
                (x["mode"], x["seed"]): x["pair"]
                for x in h["prompts"][tag]
                if x["status"] == "valid"
            }
            if len(original) != len(rows):
                raise ValueError("Missing review")
            for r in rows:
                if r["prior"] != original.pop((r["mode"], r["seed"]), None):
                    raise ValueError("Different prior explanation")
                prompts[tag].append(r | {"source_mode": r["mode"], "mode": mode})
    return h | {
        "prompts": prompts,
        "results": results,
        "counts": counts,
        "review_refs": updates["refs"],
    }


def placement_rows(data: dict, book: dict):
    """Give the two placements separate labels from the original alternatives."""
    labels = {"single": "before", "rival": "after"}
    for k, panel in data["panels"].items():
        for split in ("train", "val"):
            c = book["panels"][k]
            evidence = panel[split]
            local = evidence["placement"]
            values = detail(local)
            rec = {labels.get(key, key): val for key, val in values.items()}
            for tag in ("actual", "status", "at_01", "at_05", "at_10"):
                rec[tag] = labels.get(rec[tag], rec[tag])
            rank = evidence["all_targets"]["practical"]
            yield {
                "route": k,
                "case": c["name"],
                "extra": c["extra"],
                "split": split,
                "recipient": c["role"]["recipient"],
                "before_nmse": c["scores"][split]["models"]["fitted"]["saturating"][
                    "nmse"
                ],
                "after_nmse": evidence["after"]["nmse"],
                "overall_preference": labels.get(rank, rank),
                **rec,
                "initial_test": evidence["expanded"].get("previous"),
                "expanded_test": evidence["expanded"].get("status"),
            }


def publish(
    folder: Path,
    pin: str,
    hypothesis_pin: str,
    review_pin: str | None = None,
    placement_pin: str | None = None,
):
    root = folder / "review"
    book = ids.read(root / "data.json", pin)
    traces = ids.read(root / "traces.json", book["curves"])
    if (
        traces["refs"] != book["refs"]
        or traces["curves"].keys() != book["panels"].keys()
    ):
        raise ValueError("Unrelated plots")
    if tally.totals(book) != book["counts"]:
        raise ValueError("Summary mismatch")
    choices, trials = tables(book)
    h = ids.read(root / "hypotheses.json", hypothesis_pin)
    extra = ids.read(root / "combination.json", h["curves"])
    if (
        h["refs"]["primary"] != book["refs"]["scores"]
        or h["refs"] != extra["refs"]
        or h["results"].keys() != book["panels"].keys()
        or h["results"].keys() != extra["traces"].keys()
        or h["counts"] != challenge_score.count(h, h["results"])
    ):
        raise ValueError("Different hypothesis batches")
    supplement = {}
    if review_pin:
        updates = ids.read(root / "clarified.json", review_pin)
        if updates["refs"]["baseline"] != hypothesis_pin:
            raise ValueError("Wrong source for clarification")
        union = with_reviews(h, updates)
        reviewed = [r for r in proposed(union, book) if "initial_mode" in r]
        if reviewed:
            supplement["clarifications.csv"] = csv_file(reviewed)
        book = book | {"early": union}
    else:
        book = book | {"early": h}
    if placement_pin:
        locations = ids.read(root / "placement.json", placement_pin)
        plots = ids.read(root / "placement_traces.json", locations["traces"])
        if (
            locations["refs"]["main"] != book["refs"]["scores"]
            or locations["refs"] != plots["refs"]
            or locations["panels"].keys() != book["panels"].keys()
            or plots["curves"].keys() != book["panels"].keys()
            or locations["counts"] != placement_score.summarize(locations["panels"])
        ):
            raise ValueError("Different saturation placement analysis")
        book = book | {"placement": locations}
        supplement["placement.csv"] = csv_file(list(placement_rows(locations, book)))
    for k, panel in traces["curves"].items():
        for split, events in panel.items():
            if placement_pin and plots["curves"][k][split]:
                for event, curve in zip(events, plots["curves"][k][split], strict=True):
                    event["predictions"]["fitted"]["after"] = curve
            alt = extra["traces"][k][split]
            if alt:
                for event, curve in zip(events, alt, strict=True):
                    event["predictions"]["fitted"]["serial_saturating"] = curve
    contents = {
        **supplement,
        "hypotheses.csv": csv_file(list(proposed(h, book))),
        "REPORT.html": html(book, traces["curves"]),
        "measurements.csv": csv_file(choices),
        "predictions.csv": csv_file(trials),
    }
    for filename, value in contents.items():
        path = root / filename
        if path.is_symlink():
            raise ValueError("Unexpected link")
        path.write_text(value, encoding="utf8")
    print(len(choices), "rules", len(trials), "applications")
    print(root / "REPORT.html")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("hypothesis_pin")
    cli.add_argument("--reviews")
    cli.add_argument("--placement")
    args = cli.parse_args()
    publish(args.folder, args.pin, args.hypothesis_pin, args.reviews, args.placement)
