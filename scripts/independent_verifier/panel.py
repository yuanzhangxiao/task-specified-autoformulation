"""Stratify the transfer experiment after scoring. Labels never enter the verifier."""

from __future__ import annotations

from collections import Counter, defaultdict

from scripts.formal_evaluation import identity as ids

from . import fit_panel, outcomes, sources, training, transfer


def stratum(info: dict) -> str:
    """Acquisition descriptors for the development report."""
    if info["primary"]:
        return "Original"
    if info["percent"]:
        return f"{info['percent']}% noise"
    if info["stride"] > 1:
        return f"Every {info['stride']} samples"
    if info["law"] != "canonical":
        return f"Changed law, {info['naming']}"
    return "Names hidden" if info["naming"] == "anonymous" else "More measurements"


def same_design(a: dict, b: dict) -> bool:
    """A paired change of naming only. Do not assume the formal texts are identical."""
    return a["naming"] != b["naming"] and all(
        a[k] == b[k]
        for k in ("system", "tier", "law", "percent", "stride", "replicate")
    )


def pairing(left: dict, right: dict, lf: dict, rf: dict) -> dict:
    if lf.keys() != rf.keys():
        raise ValueError("Missing matching start")
    a, b = left["models"], right["models"]
    if a.keys() != b.keys():
        raise ValueError("Admission changed under relabeling")

    def case(x):
        return [
            (r["source"], r["target"], r["kind"], r["role"])
            for r in x["scope"]["checks"]
        ]

    def outcomes_of(x):
        return [
            (r["source"], r["target"], r["kind"], r["role"], r["status"])
            for r in x["cases"]["effects"]["checks"]
        ]

    return {
        "slots": len(lf),
        "matched": sum(lf[k]["result"] == rf[k]["result"] for k in lf),
        "admitted": len(a),
        "same_tests": sorted(case(left)) == sorted(case(right)),
        "same_verdict": sum(
            sorted(outcomes_of(a[k])) == sorted(outcomes_of(b[k])) for k in a
        ),
        "same_coverage": bool(left["scope"]["coverage"]["unbound"])
        == bool(right["scope"]["coverage"]["unbound"]),
        "same_choices": left["selection"] == right["selection"],
    }


def assessment(s: sources.Records, code: str) -> tuple[dict, dict]:
    """Authenticate all fitted objects, not just the eventual recommendations."""
    root = s.root
    graded = transfer.load(root, code)
    receipts = ids.read(root / "fits/index.json", sources.FITS)
    if graded.keys() != s.design.keys() or graded.keys() != receipts["results"].keys():
        raise ValueError("Incomplete campaign")
    fits = {}
    for key, v in graded.items():
        digest = receipts["results"][key]
        if v["fits"] != digest:
            raise ValueError("Different fitting receipts")
        slots = fit_panel.restore(
            root / "packets" / key, root / "fits" / key, digest, receipts["plan"]
        )
        if (
            slots.keys() != v["models"].keys() | v["rejected"].keys()
            or any(
                slots[n]["result"]["loss"] != m["loss"] for n, m in v["models"].items()
            )
            or any(
                slots[n]["result"]["issues"] != r["issues"]
                for n, r in v["rejected"].items()
            )
            or v["code"] not in s.specs
        ):
            raise ValueError("Wrong row-to-fit join")
        fits[key] = slots
    return graded, fits


def compare(s: sources.Records, graded: dict, fits: dict) -> dict:
    groups = defaultdict(list)
    heads = defaultdict(list)
    actors = Counter()
    types = Counter()
    failures = Counter()
    use = Counter()
    rows = {}
    for key, g in graded.items():
        info = s.design[key]
        row = outcomes.assignment(g, s.context[g["code"]])
        row.update(
            code=g["code"],
            token=key,
            condition=stratum(info),
            name=info["name"],
            system=info["system"],
        )
        rows[key] = row
        groups[row["condition"]].append(row)
        heads[row["system"]].append(row)
        for name, info2 in row["role"].items():
            grade = g["models"][name]["cases"]["effects"]["grade"]
            if info2["ordered"]:
                actors[grade + " / " + info2["ordered"]] += 1
            if info2["scope"]:
                types[info2["scope"] + " / " + grade] += 1
        failures.update(v["stage"] for v in g["rejected"].values())
        for item in fits[key].values():
            work = item["result"]["work"]
            if work:
                use.update({k: work[k] for k in ("local", "rollout")})
    pairings = []
    keys = sorted(graded)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            if same_design(s.design[a], s.design[b]):
                pairings.append(
                    {"first": a, "second": b}
                    | pairing(graded[a], graded[b], fits[a], fits[b])
                )
    return {
        "totals": outcomes.cross(list(rows.values())),
        "by_condition": {k: outcomes.cross(group) for k, group in groups.items()},
        "by_system": {k: outcomes.cross(group) for k, group in heads.items()},
        "rows": rows,
        "paired": pairings,
        "role_flags": dict(types),
        "chain": dict(actors),
        "rejected": dict(failures),
        "work": dict(use),
    }


def render_choices(s: sources.Records, key: str, row: dict, fits: dict) -> dict:
    """Display the actual fitted equations for all distinct recommendations."""
    from scripts.process_evidence import review

    packet = training.receive(s.root / "packets" / key)
    chosen = set()
    for scope in outcomes.VIEWS:
        comparison = outcomes.view(row, scope)
        chosen.update(
            comparison[k]
            for k in ("reference", "forecast", "choice", "original_science")
        )
    return {
        slot: review.render(packet.brief, packet.data.info, fits[slot])
        for slot in sorted(chosen - {None})
    }
