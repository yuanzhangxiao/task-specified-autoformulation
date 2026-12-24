"""Matched two-slot comparisons. Separate new trials, prior trials and graph counts."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import worker
from scripts.latent_predictions import signatures

from . import certificate as cert
from . import competition as trial
from . import evidence, score

PRED = {k: signatures.signature(k) for k in signatures.OPERATORS}


def cost_ledger(directories: list[Path]):
    """Look up paid costs by authenticated receipt. No generation here."""
    costs = {}
    for directory in directories:
        with (directory / "calls.jsonl").open() as f:
            for line in f:
                _, row, _ = json.loads(line)
                if row["status"] != "responded":
                    continue
                usage = row["usage"]
                if (
                    usage["total_tokens"]
                    != usage["prompt_tokens"] + usage["completion_tokens"]
                ):
                    raise ValueError("Incomplete token accounting")
                costs[worker.digest(row)] = {
                    "input": usage["prompt_tokens"],
                    "generated": usage["completion_tokens"],
                    "seconds": row["seconds"],
                }
    return costs


def result(pair: dict, predictions: dict = PRED) -> dict:
    """Measure explicit contradictions independently from library feasibility."""
    verdict = evidence.classify(pair, predictions)
    a, b = (bool(verdict[k]) for k in "AB")
    return {
        "complete": len(pair) == 2,
        "explicit": len(pair) == 2 and evidence.compare(pair["A"], pair["B"]),
        "fully_specified": len(pair) == 2
        and all("unknown" not in cert.pattern(v) for v in pair.values()),
        "first": a,
        "second": b,
        "either": a or b,
        "rescued": b and not a,
        "slots": int(a) + int(b),
        "both": a and b,
        "distinct": verdict["status"] == "distinct",
        "overlap": verdict["status"] == "overlap",
        "expanded_slots": sum(not cert.restriction(v) for v in pair.values()),
        "verdict": verdict,
    }


def tally(rows: list) -> dict:
    """One unit is a role, seed and mode, even for two independent calls."""
    flags = [k for k in result({}) if k != "verdict"]
    amounts = ("requests", "input", "generated", "seconds")
    support = {
        (v["role"], cert.pattern(claim))
        for v in rows
        for side, claim in v["pair"].items()
        if v["verdict"][side]
    }
    distinct = {(v["role"], v["verdict"]["tag"]) for v in rows if v["distinct"]}
    return {
        "n": len(rows),
        **{k: sum(v[k] for v in rows) for k in flags},
        "valid_slots": sum(len(r["pair"]) for r in rows),
        "patterns": len(support),
        "unique_sets": len(
            {
                (v["role"], tuple(v["verdict"][side]))
                for v in rows
                for side in "AB"
                if v["verdict"][side]
            }
        ),
        "unique_pairs": len(distinct),
        "roles_with_pair": len({k for k, _ in distinct}),
        "statuses": dict(Counter(v["status"] for v in rows)),
        **{k: sum(r.get(k, 0) for r in rows) for k in amounts},
    }


def collect(blocks: list, ledger: dict):
    tagged = []
    for block in blocks:
        info = {k: block[k] for k in ("mode", "role", "seed", "prior")}
        for arm in trial.CONDITIONS:
            rec = block[arm]
            row = result(rec["pair"])
            if rec["status"] == "valid" and row["verdict"] != rec["check"]:
                raise ValueError("Disagreement with the original test")
            spend = [ledger[v["receipt"]] for v in rec["costs"]]
            total = {
                k: sum(i[k] for i in spend) for k in ("input", "generated", "seconds")
            }
            if total["generated"] > worker.BUDGET:
                raise ValueError("Token cap exceeded")
            tagged.append(
                info
                | total
                | row
                | {
                    "arm": arm,
                    "status": rec["status"],
                    "pair": rec["pair"],
                    "requests": len(spend),
                }
            )
    return tagged


def crossed(rows: list):
    """First-slot draws from all distinct ordered seed pairs within role and mode."""
    groups = defaultdict(list)
    for v in rows:
        if v["arm"] == "two":
            groups[(v["role"], v["mode"])].append(v)
    out = []
    for (k, mode), items in groups.items():
        for i, j in itertools.permutations(items, 2):
            if i["seed"] == j["seed"]:
                raise ValueError("Duplicate comparison block")
            pair = {
                s: a["pair"]["A"] for s, a in (("A", i), ("B", j)) if "A" in a["pair"]
            }
            out.append(
                {
                    "role": k,
                    "mode": mode,
                    "pair": pair,
                    **result(pair),
                    "status": "valid" if len(pair) == 2 else "incomplete",
                }
            )
    return tally(out)


def paired(rows: list, other: str) -> dict:
    """Same difficulty and decoding. Never count a dropout as successful."""
    by_arm = defaultdict(dict)
    for row in rows:
        by_arm[row["arm"]][(row["role"], row["mode"], row["seed"])] = row
    a, b = by_arm["competing"], by_arm[other]
    if a.keys() != b.keys() or len(a) + len(b) != sum(
        r["arm"] in ("competing", other) for r in rows
    ):
        raise ValueError("Unmatched conditions")

    def wins(field, keys):
        changes = [int(a[k][field]) - int(b[k][field]) for k in keys]
        return {
            "wins": sum(d > 0 for d in changes),
            "ties": changes.count(0),
            "losses": sum(d < 0 for d in changes),
            "difference": sum(changes),
        }

    common = [k for k in a if a[k]["complete"] and b[k]["complete"]]
    return {
        "all": {
            f: wins(f, a)
            for f in (
                "complete",
                "explicit",
                "either",
                "both",
                "slots",
                "distinct",
                "expanded_slots",
            )
        },
        "complete": {
            v: wins(v, common) for v in ("explicit", "either", "slots", "distinct")
        },
        "by_role": {
            k: wins("distinct", [x for x in a if x[0] == k])
            for k in sorted({s[0] for s in a})
        },
    }


def graph_trials(rows: list, mapping: dict, panels: dict):
    """Selection uses only training metrics, with post-selection validation."""
    tests = set()
    decisions = []
    for k, panel in panels.items():
        train = panel["metrics"]["train"]
        for row in rows:
            if row["role"] != mapping[k]:
                continue
            sides = row["verdict"]
            first = evidence.choose(train, sides["A"])
            chosen = evidence.choose(train, sorted(set(sides["A"] + sides["B"])))
            if row["distinct"]:
                tests.add((k, sides["tag"]))
            decisions.append(
                {
                    "graph": k,
                    "first": first,
                    "either": chosen,
                    **{
                        s: score.compare(panel["metrics"][s], first, chosen)
                        for s in ("train", "val")
                    },
                }
            )

    def count_measures(split):
        counts = Counter()
        for k, tag in tests:
            z = panels[k]["tests"][tag][split]
            counts[z["issue"] or z["match"]] += 1
        return {"exclusive": counts["left"] + counts["right"], "counts": dict(counts)}

    def comparisons(split):
        vals = [d[split] for d in decisions]
        paired = [v for v in vals if "value" in v]
        return {
            "raw": dict(Counter(v["status"] for v in vals)),
            "practical": dict(Counter(v["practical"] for v in paired)),
            "means": None
            if not paired
            else [fmean(v[w] for v in paired) for w in ("base", "value")],
        }

    return {
        "opportunities": len(decisions),
        "first": sum(d["first"] is not None for d in decisions),
        "either": sum(d["either"] is not None for d in decisions),
        "unique_measurements": len(tests),
        "tags": [list(x) for x in sorted(tests)],
        "select": {s: comparisons(s) for s in ("train", "val")},
        "assess": {s: count_measures(s) for s in ("train", "val")},
    }


def summarize(rows, models, mapping):
    all_results = {}
    for cohort, prior in (("new", False), ("historical", True), ("pooled", None)):
        block = [r for r in rows if prior is None or r["prior"] == prior]
        for label in ("both", *trial.MODES):
            selected = [r for r in block if label == "both" or r["mode"] == label]
            arms = {}
            for arm in trial.CONDITIONS:
                work = [v for v in selected if v["arm"] == arm]
                arms[arm] = tally(work) | {
                    "by_role": {
                        k: tally([r for r in work if r["role"] == k])
                        for k in sorted(set(mapping.values()))
                    },
                    **{
                        group: graph_trials(
                            work,
                            mapping,
                            {k: v for k, v in models.items() if v["extra"] == extra},
                        )
                        for group, extra in (("frozen", False), ("additional", True))
                    },
                }
            all_results[cohort + "_" + label] = {
                "arms": arms,
                "crossed": crossed(selected),
                "paired": {a: paired(selected, a) for a in trial.CONDITIONS[1:]},
            }
    return all_results


def run(root: Path, prev: Path, response: str, score_pin: str) -> str:
    batch = ids.read(root / "comparison.json", response)
    plan = ids.read(root / "comparison_plan.json", batch["plan"])
    if trial.run(root, prev, plan["original"], "audit", batch["plan"]) != response:
        raise ValueError("Request journal changed")
    det = root / "deterministic"
    control = ids.read(det / "scores.json", score_pin)
    decisions = ids.read(det / "decisions.json", control["decisions"])
    original = ids.read(det / "catalogue.json", decisions["catalogue"])
    if plan["mapping"] != original["mapping"]:
        raise ValueError("Wrong cohort for matched comparisons")
    receipts = cost_ledger(
        [prev / "jobs" / "first", *[root / "jobs" / k for k in plan["jobs"]]]
    )
    tagged = collect(batch["rows"], receipts)
    counts = summarize(tagged, control["rows"], plan["mapping"])
    with _lock(root):
        return ids.write(
            root / "matched.json",
            {
                "responses": response,
                "scores": score_pin,
                "source": ids.sha(Path(__file__)),
                "rows": tagged,
                "counts": counts,
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("comparison")
    cli.add_argument("scores")
    a = cli.parse_args()
    print(run(a.root, a.previous, a.comparison, a.scores))
