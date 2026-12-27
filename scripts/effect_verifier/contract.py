"""Compile cited claims independently of fitted equations or desired grades."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import requirements
from scripts.mechanism_scope import obligations
from scripts.process_evidence import clauses

from . import language as lang
from . import reader
from .language import Atom

ARMS = ("main", "reverse")
# These implications describe the mathematical vocabulary, not a physical system.
# They apply to the same ordered pair only. A change in a level does not fix a rate.
IMPLIES = {
    "exclusive_relay": {"upstream", "path"},
    "positive_relay": {"upstream", "positive_path", "path"},
    "negative_relay": {"upstream", "negative_path", "path"},
    "increases_rate": {"positive_path", "path"},
    "decreases_rate": {"negative_path", "path"},
    "positive_path": {"path"},
    "negative_path": {"path"},
    "upstream": {"path"},
    "inhibitory_return": {"return_loop"},
    "excitatory_return": {"return_loop"},
}
EFFECTS = frozenset(
    {
        "weakening",
        "reinforcement",
        "higher_level",
        "lower_level",
        "opposition",
        "adaptation",
    }
)
OPPOSITES = {"weakening": "reinforcement", "higher_level": "lower_level"}
BINDING = frozenset({"required", "forbidden"})


def consequences(a: Atom):
    return {a, *(Atom(a.source, a.target, k) for k in IMPLIES.get(a.kind, ()))}


def _decision(a: Atom, counts, issues):
    support = counts.get("required", 0)
    ban = counts.get("forbidden", 0)
    if support and ban:
        issues.append(f"opposite instructions for {a.code()}")
    if max(support, ban) >= 3:
        return "required" if support > ban else "forbidden"
    if max(support, ban) == 2:
        return "disputed"
    return "optional" if counts.get("optional", 0) >= 3 else "minority"


def consensus(row: dict):
    """Do not mix differently worded bullets or count one seed more than once."""
    ballots = row["ballots"]
    if sorted(v["seed"] for v in ballots) != list(lang.SEEDS):
        raise ValueError("Missing or duplicated vote")
    counts = defaultdict(lambda: defaultdict(set))
    direct = defaultdict(lambda: defaultdict(set))
    text = row["statement"]
    legal = set(lang.choices(row["aliases"]))
    covered = 0
    for v in ballots:
        if v["status"] != "parsed":
            continue
        if v["answer"]["coverage"] != "complete":
            continue
        seen = set()
        for item in v["answer"]["items"]:
            code, role = item["property"], item["role"]
            span = item["quote"].strip()
            if (
                code in seen
                or code not in legal
                or role not in lang.ROLES
                or len(span) < 3
                or span not in text
            ):
                raise ValueError("Unverified scientific ballot")
            seen.add(code)
            a = Atom.read(code)
            direct[a][role].add(v["seed"])
            for p in consequences(a) if role == "required" else {a}:
                counts[p][role].add(v["seed"])
        covered += 1
    issues = [] if covered >= 3 else ["not enough complete readings"]
    labels = {}
    for atom, votes in sorted(counts.items()):
        c = {name: len(seeds) for name, seeds in votes.items()}
        labels[atom] = _decision(atom, c, issues)
    keep = {a for a, v in labels.items() if v == "required"}
    redundant = set().union(*(consequences(a) - {a} for a in keep))
    records = []
    for a, role in labels.items():
        if role == "disputed":
            issues.append(f"disputed {a.code()}")
        if a in redundant and role == "required":
            role = "entailed"
        records.append(
            {
                **asdict(a),
                "role": role,
                "citation": row["line"],
                "quote": text,
                "test": "effect" if a.kind in EFFECTS else "structure",
                "votes": {r: sorted(q) for r, q in counts[a].items()},
                "explicit": {r: sorted(q) for r, q in direct[a].items()},
            }
        )
    return {"items": records, "issues": issues, "complete_ballots": covered}


def atom(item: dict):
    return Atom(item["source"], item["target"], item["kind"])


def build(brief: Brief, rows: list[dict], earlier: list[dict]):
    """Bind graph facts first. A lost exclusion never becomes optional by omission."""
    statements = clauses.statements(brief)
    if {row["line"]: row["statement"] for row in rows} != statements or len(
        rows
    ) != len(statements):
        raise ValueError("Different public text or missing bullet")
    entries = []
    issues = []
    counts = {}
    for row in sorted(rows, key=lambda t: t["line"]):
        if row["aliases"] != brief.keys:
            raise ValueError("Changed scientific endpoints")
        result = consensus(row)
        entries.extend(result["items"])
        counts[row["line"]] = result["complete_ballots"]
        issues.extend(f"{row['line']} {msg}" for msg in result["issues"])
    obligations = [a for a in entries if a["role"] in BINDING]
    present = {(r["citation"], atom(r)) for r in obligations if r["role"] == "required"}
    for record in earlier:
        if (
            record["kind"] == "exclusive_relay"
            and (record["citation"], atom(record)) not in present
        ):
            issues.append("earlier exclusion disputed")
            obligations.append(
                {
                    **asdict(atom(record)),
                    "role": "required",
                    "citation": record["citation"],
                    "quote": record["quote"],
                    "test": "structure",
                    "retained_exclusion": True,
                }
            )
    positives = set().union(
        *(consequences(atom(r)) for r in obligations if r["role"] == "required")
    )
    for item in obligations:
        a = atom(item)
        if item["role"] == "forbidden" and a in positives:
            issues.append(f"required and forbidden {a.code()}")
        if (
            a.kind in OPPOSITES
            and a in positives
            and Atom(a.source, a.target, OPPOSITES[a.kind]) in positives
        ):
            issues.append(f"opposite signs on {a.code()}")
    coverage = requirements.coverage(
        brief, {"claims": obligations, "missing": issues, "uncovered": {}}
    )
    return {
        "formal": [list(v) for v in brief.clauses()],
        "inputs": list(brief.required),
        "counts": counts,
        "checks": obligations,
        "readings": entries,
        "coverage": coverage,
        "issues": sorted(set(issues)),
    }


def lock(base: Path, folder: Path, controls: Path, plan: str):
    """Recompute every reading from sealed request logs before considering fits."""
    pin = reader.run(base / "orion-expansion-pilot-20261226", controls, folder, plan)
    receipts = ids.read(folder / "votes.json", pin)
    briefs, prior = obligations.public_only(base)
    arms = {}
    for name in ARMS:
        groups = defaultdict(list)
        for item in receipts["rows"]:
            if item["arm"] == name:
                groups[item["key"]].append(item)
        if groups.keys() - briefs.keys():
            raise ValueError("Unknown public interpretation")
        arms[name] = {
            k: build(b, groups[k], prior[k]["strict"])
            for k, b in sorted(briefs.items())
        }
    extras = {r["key"]: consensus(r) for r in receipts["rows"] if r["arm"] == "control"}
    return ids.write(
        folder / "contracts.json",
        {
            "source": ids.sha(Path(__file__)),
            "votes": pin,
            "plan": plan,
            "previous": ids.content_hash(prior),
            "arms": arms,
            "controls": extras,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "folder", "controls"):
        cli.add_argument(name, type=Path)
    cli.add_argument("plan")
    print(lock(**vars(cli.parse_args())))
