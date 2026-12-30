"""Build an offline inspection copy from already locked scores and forecasts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids

from . import recount, registry, statistics

POLICIES = ("frozen", "library", "successor", "algorithm", "algorithm_library")


def _display(tag: str, path: Path, base: bool) -> dict:
    model = ids.read(path / "interpretation.json", tag)
    if base:
        primary = model["primary"]
        entry = (
            model["models"][model["mapping"][primary]["forecast"]] if primary else None
        )
        return {
            "equations": entry["equations"] if entry else [],
            "aliases": model["aliases"],
            "time_unit": model["time_divisor"],
        }
    return {
        "equations": model["equations"],
        "aliases": {
            k: {"channel": signal, "divisor": model["settings"]["scale"][signal]}
            for k, signal in model["keys"].items()
        },
        "time_unit": model["settings"]["duration"],
    }


def _equations(
    root: Path, key: str, arm: str, policy: str, tag: str, training: dict
) -> dict:
    hybrid = "." in arm
    path = root / "fits" / key / (arm.split(".")[1] if hybrid else "algorithm")
    done = p.load(
        path / "done.json",
        training["jobs"][str(path.relative_to(root / "fits"))]["receipt"],
    )
    actions = p.load(path / "screened.json", done["source"])["actions"]
    base = policy in ("frozen", "algorithm")
    if base:
        folder, step = "frozen", actions["frozen"]
    elif policy == "successor":
        folder, step = "successor", done.get("continuation", actions["offer"])
    else:
        folder, step = "library", actions["library"]
    result = step["result"]
    if result[p.SEAL] != tag or done["models"][arm] != tag:
        raise ValueError("Detached explanation")
    return _display(result["interpretation"], path / folder, base)


def _put(path: Path, data: bytes) -> str:
    sha = hashlib.sha256(data).hexdigest()
    if path.is_symlink():
        raise ValueError("Invalid report path")
    if not path.exists():
        with path.open("xb") as output:
            output.write(data)
    if ids.sha(path) != sha:
        raise ValueError("Report differs from prior copy")
    return sha


def page(template: str, doc: dict) -> bytes:
    """Provider expressions are displayed as plain text, never interpreted."""
    if template.count("{{CONTENT}}") != 1:
        raise ValueError("Template needs exactly one data block")
    body = json.dumps(
        doc, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    safe = body.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    return template.replace("{{CONTENT}}", safe).encode()


def _public(root: Path, meta: dict) -> tuple[str, dict]:
    registry.packet_identity(root, meta)
    packet, _ = registry.public_paths(root, meta)
    questions = recount._locked(root / meta["schedules"], meta["sha256"]["schedules"])
    slots = recount._factorial(questions["batch"])
    inputs = {s: t["inputs"] | t["auxiliaries"] for s, t in slots.items()}
    return (packet / "proposer_prompt.txt").read_text(), {
        "time": slots["0"]["time"],
        "inputs": inputs,
    }


def _policy_order() -> dict:
    return {a: key for key in POLICIES for a in statistics.variants(key)}


def _flatten(scores: dict, train: dict) -> list[dict]:
    result = []
    for name, detail in sorted(scores["cases"].items()):
        row = {"id": name, "family": scores["families"][name]}
        for key in POLICIES:
            arms = statistics.variants(key)
            entry = train["cases"][name]
            row[key] = mean(detail[x]["nmse"] for x in arms)
            for measure in ("A", "B"):
                row[key + "_" + measure] = mean(
                    detail[x]["effects"][measure]["nmse"] for x in arms
                )
            row[key + "_supported"] = sum(entry[x]["formal"] for x in arms)
            row[key + "_starts"] = mean(
                entry[x]["initial_starts"]
                + entry[x]["revision_starts"]
                + entry[x]["extra_starts"]
                for x in arms
            )
            row[key + "_calls"] = mean(
                entry[x]["initial_calls"]
                + entry[x]["revision_calls"]
                + entry[x]["extra_calls"]
                for x in arms
            )
        auto = statistics.variants("successor")
        row["invited"] = sum(entry[x]["invitation"] for x in auto)
        row["proposal_selected"] = sum(entry[x]["source"] == "proposal" for x in auto)
        result.append(row)
    return result


def _csv(rows: list[dict]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: (
                    "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "@", "-", "+"))
                    else v
                )
                for key, v in row.items()
            }
        )
    return buffer.getvalue().encode()


def build(panel: Path, root: Path, pin: str, reference: Path, output: Path) -> dict:
    scores = ids.read(root / "analysis/recount.json", pin)
    provenance = scores["inputs"]
    truth = recount._locked(reference, provenance["truth"])["systems"]
    observations = p.load(root / "analysis/training.json", provenance["assigned"])
    training = p.load(root / "training/lock.json", observations["training"])
    lock = recount._locked(root / "issued/lock.json", provenance["issued"])
    roster = registry.cases(panel, lock["manifest_sha256"])
    by_arm = {(v["id"], v["arm"]): v for v in lock["records"]}
    template = Path(__file__).with_name("review.html").read_text()
    if output.is_symlink():
        raise ValueError("No linked directory")
    output.mkdir(parents=True, exist_ok=True)
    cases = _flatten(scores, observations)
    files = {"systems.csv": _put(output / "systems.csv", _csv(cases))}
    summary = scores["summary"]
    keys = (
        "successor-frozen",
        "successor-library",
        "library-frozen",
        "frozen-algorithm",
        "successor-algorithm",
        "algorithm_library-algorithm",
    )
    contrasts = {
        k: {x: y for x, y in summary["comparisons"][k]["nmse"].items() if x != "cases"}
        for k in keys
    }
    overview = {
        "panels": summary["policies"],
        "criteria": scores["recommendation"],
        "rows": cases,
        "contrasts": contrasts,
        "changes": scores["transitions"],
    }
    files["index.html"] = _put(output / "index.html", page(template, overview))
    detail = []
    for row in cases:
        key = row["id"]
        text, example = _public(panel, roster[key])
        example.update(
            {
                "id": key,
                "description": text,
                "family": row["family"],
                "stratum": truth[key]["stratum"],
                "truth": truth[key]["targets"],
                "variants": {},
                "cases": [r["id"] for r in cases],
            }
        )
        for arm, policy in _policy_order().items():
            meta = observations["cases"][key][arm]
            pred = recount._locked(
                root / "issued" / key / arm / "forecasts.json",
                by_arm[key, arm]["sha256"],
            )
            if pred["model"] != meta["model"]:
                raise ValueError("Wrong plotted model")
            response = {
                k: v["forecast"]["curve"]["targets"]
                for k, v in pred["responses"].items()
            }
            stats = scores["cases"][key][arm]
            example["variants"][arm] = {
                "approach": policy,
                "curves": response,
                "performance": stats,
                "work": meta,
                "description": _equations(
                    root, key, arm, policy, meta["model"], training
                ),
            }
            for slot, values in stats["events"].items():
                for name, loss in values["targets"].items():
                    detail.append(
                        {
                            "id": key,
                            "family": row["family"],
                            "label": arm,
                            "slot": slot,
                            "output": name,
                            "nmse": loss,
                            "supported": values["supported"],
                            "fallback": values["fallback"],
                            "source": meta["source"],
                            "model": meta["model"],
                        }
                    )
        name = "case-" + key + ".html"
        files[name] = _put(output / name, page(template, example))
    files["target-errors.csv"] = _put(output / "target-errors.csv", _csv(detail))
    return {
        "files": len(files),
        "manifest": p.save(output / "manifest.json", {"recount": pin, "files": files}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("panel", "root", "recount", "reference", "output"):
        parser.add_argument(arg, type=str if arg == "recount" else Path)
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.panel, args.root, args.recount, args.reference, args.output)
        )
    )


if __name__ == "__main__":
    main()
