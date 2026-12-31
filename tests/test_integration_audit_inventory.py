"""Check links, static reach, observed calls and immutable audit tables."""

from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p
from scripts.integration_audit import index, inventory, smoke

SOURCE = "scripts/m/toy.py"
SAMPLE = """## Checks
### Trace
| ID | Name | Discovery | Library | Routed | Combined | Reading | Sources |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C01 | Filter | Log | Log | Part | On | Limited | [toy.A.b](../scripts/m/toy.py#L2) |
## Fitting
### Replay
| F01 | Control | Off | Off | If | If | Limited | [toy.A](../scripts/m/toy.py#L1) |
"""


def examples():
    return {SOURCE: index.parse(SOURCE, "class A:\n    def b(self): pass\n")}


def test_reflection_and_imports_do_not_infer_active_status():
    symbol = index.parse(
        SOURCE,
        "from . import sibling\nfrom ..other import leaf\n"
        "def skip():\n    import scripts.extra\n",
    )
    assert {
        "scripts.m.sibling",
        "scripts.other.leaf",
        "scripts.extra",
    } <= symbol.references
    graph = {
        "root": {"scripts", "skip"},
        "scripts": {"root"},
        "skip": set(),
        "x": set(),
    }
    assert index.closure(graph, ("root",)) == {"root", "scripts", "skip"}
    with pytest.raises(ValueError):
        index.closure(graph, ("missing",))
    entries = inventory.parse_register(SAMPLE, examples())
    mods = {SOURCE: dict.fromkeys(index.ROOTS, True)}
    rows, files = inventory.render(
        entries, mods, {"scripts.m.toy.A.b": {"branch/call"}}
    )
    assert files[0]["register_links"] == "C01 F01"
    assert rows[0]["example_symbol_call"] == "branch/call"
    assert rows[0]["discovery"] == "Log" and rows[1]["discovery"] == "Off"
    assert inventory.count(entries)["Fitting"]["combined"] == {"If": 1}


@pytest.mark.parametrize(
    "old,new",
    [
        ("Log", "unknown"),
        ("toy.A.b", "wrong.A.b"),
        ("#L2", "#L1"),
        ("F01", "C01"),
        ("[toy.A]", "[Missing"),
        ("Control", "Filter"),
    ],
)
def test_invalid_inventory_rejected(old, new):
    with pytest.raises(ValueError):
        inventory.parse_register(SAMPLE.replace(old, new), examples())


def test_inventory_replay_rejects_csv_changes(tmp_path, monkeypatch):
    file = tmp_path / "input.md"
    file.write_text(SAMPLE)
    monkeypatch.setattr(inventory, "DOCUMENT", file)
    monkeypatch.setattr(index, "snapshot", lambda: {SOURCE: "pinned"})
    monkeypatch.setattr(
        index,
        "index",
        lambda _: (examples(), {SOURCE: dict.fromkeys(index.ROOTS, True)}),
    )
    initial = inventory.run(tmp_path)
    assert initial["families"] == 2 and initial["links"] == 2
    assert inventory.run(tmp_path, verify=True) == initial
    (tmp_path / "decisions.csv").write_text("Other\n")
    with pytest.raises(ValueError, match="CSV"):
        inventory.run(tmp_path)


def test_validate_branch_evidence(tmp_path):
    observer = smoke.Observer()
    with pytest.raises(ValueError, match="Incomplete"):
        observer.summary()
    observer.outcomes = dict.fromkeys(smoke.CASES, "passed")
    with pytest.raises(ValueError, match="Missing"):
        observer.summary()
    for phase, methods in smoke.EXPECT.items():
        for method in methods:
            observer.events[phase].add(("outside", "scripts." + method))
    observed = observer.summary()
    assert set(observed) == set(smoke.EXPECT)
    file = tmp_path / "record.json"
    p.save(
        file, {"observed": observed, "tests": {}, "script": p.sha(Path(smoke.__file__))}
    )
    with pytest.raises(ValueError, match="synthetic provenance"):
        inventory.traced_calls(file)
