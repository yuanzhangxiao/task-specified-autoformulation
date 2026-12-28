"""Check that only missing proxy scores changed and repeat fits agree exactly.

The first run may use a different ranking implementation. Read its sealed
artifacts without importing or running an old version of the constructor.
No validation schedules or observations are used.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids


def check_options(first: dict, second: dict) -> int:
    """Match full menus, including losses, exclusions, starts and ranking inputs."""
    expected = {}
    count = 0
    for key, row in first["options"].items():
        # Independent diagnostic for these menus. All linearly eliminated
        # stock models have an informed start, even at zero regression error.
        if row["family"] == "shared_balance" and row["seeds"] == [None, None]:
            if row["screen"] != 0.0:
                raise ValueError("Unexpected original regression placeholder")
            row = row | {"screen": None}
            count += 1
        expected[key] = row
    if ids.content_hash(first | {"options": expected}) != ids.content_hash(second):
        raise ValueError("Unexplained change in the menu or its provenance")
    return count


def enrollment(root: Path, pin: str) -> tuple[str, dict]:
    index = ids.read(root / "menus/index.json", pin)
    method = ids.read(root / "menus/protocol.json", index["plan"])
    cohort = method["enrolled"]
    inputs = ids.read(root / "enroll/index.json", cohort)
    ids.read(root / "menus/masked.json", ids.content_hash({"index": pin}))
    if inputs["pools"].keys() != index["pools"].keys():
        raise ValueError("Incomplete panel")
    return cohort, index["pools"]


def menu_diff(a: Path, b: Path, first: str, second: str) -> dict:
    """Require the identical enrollment and per-packet proposal identities."""
    ca, left = enrollment(a, first)
    cb, right = enrollment(b, second)
    if ca != cb or left.keys() != right.keys():
        raise ValueError("Different enrollment")
    counts = Counter()
    affected = {}
    for packet, table in sorted(left.items()):
        if right[packet].keys() != table.keys():
            raise ValueError("Different invitations")
        for name, v in sorted(table.items()):
            w = right[packet][name]
            if v == w and "pin" not in v:
                continue
            if w != v | {"plan": w["plan"], "pin": w["pin"]}:
                raise ValueError("Different parent eligibility, roles or work")
            file = Path("menus") / packet / (name + ".json")
            x = ids.read(a / file, v["pin"])
            y = ids.read(b / file, w["pin"])
            if x["plan"] != v["plan"] or y["plan"] != w["plan"]:
                raise ValueError("Mismatched menu record")
            number = check_options(x["value"], y["value"])
            counts.update(menus=1, entries=len(x["value"]["options"]), changed=number)
            if number:
                affected[packet + "/" + name] = number
    return {"enrolled": ca, "counts": dict(counts), "affected": affected}


def outcomes(root: Path, pin: str) -> tuple[dict, dict]:
    """Read each charged training record through its masked-replay seal."""
    replay = ids.read(root / "repeated/index.json", pin)
    method = ids.read(root / "repeated/method.json", replay["method"])
    plan = ids.read(root / "fit/protocol.json", method["plan"])
    fit = ids.read(root / "fit/index.json", replay["fit"])
    guard = ids.read(root / "guard/index.json", replay["control"])
    supplement = ids.read(root / "guard/method.json", guard["method"])
    if (
        fit["plan"] != method["plan"]
        or supplement["fit"] != replay["fit"]
        or supplement["prescribed"] != method["plan"]
    ):
        raise ValueError("Different fit receipt")
    enrolled = enrollment(root, plan["menus"])[0]
    observed = {}
    for path in sorted((root / "repeated").glob("packet_*/*.json")):
        tag = path.stem
        row = ids.read(path, replay["receipts"][tag])
        if row["old"] != row["new"] or row["tag"] != replay["method"]:
            raise ValueError("Masking changed an outcome")
        rel = Path("cache") / path.parent.name / path.name
        old = root / "fit" / rel
        if not old.is_file():
            old = root / "guard" / rel
        record = ids.read(old, row["old"])
        if record["plan"] != tag or tag in observed:
            raise ValueError("Duplicate or misbound calculation")
        # The plan changes when the ranking program does. The equations,
        # start, data and every substantive field must remain identical.
        content = {k: v for k, v in record.items() if k not in {ids.DIGEST, "plan"}}
        observed[tag] = (
            ids.content_hash([enrolled, path.parent.name, record["option"]]),
            ids.content_hash(content),
        )
    if observed.keys() != replay["receipts"].keys():
        raise ValueError("Missing fit record")
    values = dict(observed.values())
    if len(values) != len(observed):
        raise ValueError("Duplicated numerical recipes")
    return plan, values


def shared(left: dict, right: dict) -> dict:
    """Do not average away a mismatch in even one common fit."""
    same = left.keys() & right.keys()
    if not same or any(left[k] != right[k] for k in same):
        raise ValueError("Cannot confirm common numerical results")
    return {
        "original": len(left),
        "corrected": len(right),
        "identical": len(same),
        "removed": len(left) - len(same),
        "new": len(right) - len(same),
    }


def compare(a: Path, b: Path, first: str, second: str, mode: str) -> str:
    if mode == "menus":
        result = menu_diff(a, b, first, second)
    elif mode == "fits":
        pa, left = outcomes(a, first)
        pb, right = outcomes(b, second)
        changed = pa["code"] | {"priority.py": pb["code"]["priority.py"]}
        expected = pa | {
            "code": changed,
            "menus": pb["menus"],
            ids.DIGEST: pb[ids.DIGEST],
        }
        if pb != expected:
            raise ValueError("Different optimizer, budget or non-ranking code")
        result = {
            "menus": menu_diff(a, b, pa["menus"], pb["menus"]),
            "fits": shared(left, right),
        }
    else:
        raise ValueError("Expected menus or fits")
    payload = {
        "original": first,
        "corrected": second,
        "source": ids.sha(Path(__file__)),
        "comparison": result,
    }
    return ids.write(b / "comparison" / (mode + ".json"), payload)[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("menus", "fits"))
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("first")
    parser.add_argument("second")
    args = parser.parse_args()
    print(compare(args.a, args.b, args.first, args.second, args.mode))
