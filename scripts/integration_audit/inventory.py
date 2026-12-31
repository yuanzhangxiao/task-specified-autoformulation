"""Check the human-reviewed decision register against exact Python source anchors.

The optional branch trace records calls to a linked symbol. It does not elevate
an entry to decision-making status. That judgment requires following its consumer.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p

from . import index as code

DOCUMENT = code.ROOT / "docs" / "PHASE_C_INTEGRATION_AUDIT_REGISTER.md"
ARMS = ("discovery", "library", "routed", "combined")
STATUS = ("On", "If", "Part", "Log", "Off")
SECTIONS = {"Checks": "C", "Fitting": "F"}
LINK = re.compile(
    r"\[([\w.]+)\]\(\.\./((?:src/autoformalism|scripts)/[\w/]+\.py)#L(\d+)\)"
)


def parse_register(text: str, sources: dict[str, code.Source]) -> list[dict]:
    """Treat each reviewed family as one row, irrespective of number of links."""
    out = []
    kind = topic = ""
    seen = set()
    ids = set()
    for line in text.splitlines():
        if line.startswith("## "):
            kind = line[3:].strip()
            topic = ""
        if line.startswith("### "):
            topic = line[4:].strip()
        if not line.startswith("|") or line.startswith(("| ID |", "| ---")):
            continue
        cells = [s.strip() for s in line.strip("|").split("|")]
        if (
            not topic
            or kind not in SECTIONS
            or len(cells) != 8
            or not all(cells)
            or not re.fullmatch(SECTIONS[kind] + "[0-9]{2,3}", cells[0])
            or cells[0] in ids
            or cells[1].casefold() in seen
            or not set(cells[2:6]) <= set(STATUS)
        ):
            raise ValueError(f"Invalid or duplicate decision row {cells[0]}")
        links = []
        for symbol, path, line_number in LINK.findall(cells[-1]):
            name = symbol.removeprefix(Path(path).stem + ".")
            if (
                name == symbol
                or path not in sources
                or sources[path].definitions.get(name) != int(line_number)
            ):
                raise ValueError(f"Stale source anchor {cells[0]} {path} {name}")
            links.append((path, sources[path].name + "." + name))
        if (
            not links
            or LINK.sub("", cells[-1]).strip()
            or len(set(links)) != len(links)
        ):
            raise ValueError(f"Invalid source list {cells[0]}")
        ids.add(cells[0])
        seen.add(cells[1].casefold())
        out.append(
            {
                "id": cells[0],
                "kind": kind,
                "topic": topic,
                "name": cells[1],
                **dict(zip(ARMS, cells[2:6], strict=True)),
                "reading": cells[6],
                "links": links,
            }
        )
    if {r["kind"] for r in out} != SECTIONS.keys():
        raise ValueError("Incomplete register")
    return out


def count(entries: list[dict]) -> dict:
    totals = {}
    for kind in SECTIONS:
        selected = [r for r in entries if r["kind"] == kind]
        totals[kind] = {arm: dict(Counter(r[arm] for r in selected)) for arm in ARMS}
    return totals


def traced_calls(path: Path) -> tuple[str, dict[str, set[str]]]:
    """Bind observed examples to the original script and unchanged test sources."""
    from . import smoke

    receipt = p.load(path)
    expected = {
        "tests/test_" + name.replace("::", ".py::"): p.sha(
            code.ROOT / ("tests/test_" + name.split("::")[0] + ".py")
        )
        for name in smoke.CASES.values()
    }
    if (
        receipt["script"] != p.sha(Path(smoke.__file__))
        or receipt["tests"] != expected
        or smoke.EXPECT.keys() != receipt["observed"].keys()
    ):
        raise ValueError("Unmatched synthetic provenance")
    called = {}
    for phase, values in receipt["observed"].items():
        calls = {child for _, child in values["edges"]}
        if not {"scripts." + item for item in smoke.EXPECT[phase]} <= calls:
            raise ValueError("Incomplete synthetic trace")
        for child in calls:
            called.setdefault(child, set()).add(phase)
    return p.digest(receipt), called


def csv_bytes(rows: list[dict]) -> bytes:
    """Only local code names and author-written text are exported."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def ensure_csv(path: Path, rows: list[dict], verify: bool) -> str:
    data = csv_bytes(rows)
    if path.is_symlink():
        raise ValueError("Linked CSV")
    if not path.exists() and not verify:
        with path.open("xb") as stream:
            stream.write(data)
    if not path.is_file() or path.read_bytes() != data:
        raise ValueError(f"CSV changed or missing at {path}")
    return p.sha(path)


def render(entries, modules, called):
    """Add static and dynamic hints without overwriting the reviewed statuses."""
    linked = {}
    rows = []
    for entry in entries:
        live = set()
        observed = set()
        symbols = []
        for path, symbol in entry["links"]:
            live.update(arm for arm in code.ROOTS if modules[path][arm])
            observed.update(called.get(symbol, set()))
            symbols.append(symbol)
            linked.setdefault(path, []).append(entry["id"])
        rows.append(
            {
                **{k: v for k, v in entry.items() if k != "links"},
                "symbols": " ".join(symbols),
                "any_link_in_static_imports": " ".join(sorted(live)),
                "example_symbol_call": " ".join(sorted(observed)),
            }
        )
    all_files = [
        {"path": k, **v, "register_links": " ".join(sorted(set(linked.get(k, []))))}
        for k, v in modules.items()
    ]
    return rows, all_files


def run(dest: Path, trace: Path | None = None, *, verify=False) -> dict:
    files = code.snapshot()
    sources, modules = code.index(files)
    entries = parse_register(DOCUMENT.read_text(encoding="utf-8"), sources)
    tag, called = traced_calls(trace) if trace else (None, {})
    plan = {
        "snapshot": code.BASE,
        "files": p.digest(files),
        "register": p.sha(DOCUMENT),
        "tool": [p.sha(Path(__file__)), p.sha(Path(code.__file__))],
        "trace": tag,
    }
    seal = p.save(dest / "plan.json", plan, verify=verify)
    rows, all_files = render(entries, modules, called)
    data = {
        "plan": seal,
        "decisions": ensure_csv(dest / "decisions.csv", rows, verify),
        "imports": ensure_csv(dest / "modules.csv", all_files, verify),
        "modules": len(modules),
        "tests": len(files) - len(modules),
        "links": sum(len(entry["links"]) for entry in entries),
        "families": len(rows),
        "example_coverage": sum(bool(r["example_symbol_call"]) for r in rows),
        "statuses": count(entries),
    }
    return {"seal": p.save(dest / "inventory.json", data, verify=verify), **data}


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    print(json.dumps(run(args.dest, args.trace, verify=args.verify), sort_keys=True))


if __name__ == "__main__":
    main()
