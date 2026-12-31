"""Confirm actual call edges in a small suite of local synthetic controls.

The setup of the end-to-end test includes other comparison arms. Its call phase
exercises the verified, standalone continuation. The other four tests are
branch checks only. Names and edges are collected, never arguments or replies.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from scripts.discovery_llm import protocol as p

CASES = {
    "standalone": (
        "robust_transfer_single::"
        "test_one_command_agrees_with_panel_and_never_reuses_an_unknown_packet"
    ),
    "revision": "model_discovery_pipeline::test_repair_and_replay",
    "routed": (
        "protected_functions_routes::"
        "test_graph_repair_matches_count_and_removal_is_a_real_replay"
    ),
    "compact": (
        "robust_transfer_menu::"
        "test_on_clean_matched_data_strong_missing_input_improves_and_resume_is_exact"
    ),
    "fallback": (
        "robust_transfer_deploy::"
        "test_qualified_alternative_keeps_domain_and_loses_support_on_failure_only"
    ),
}
EXPECT = {
    "standalone/setup": (
        "model_discovery.construct.nominate_all",
        "process_evidence.optimize.attempt",
        "function_revision.policy.first",
        "protected_functions.opportunity.review",
    ),
    "standalone/call": (
        "protected_functions.single.continue_fit",
        "robust_transfer.single.continue_fit",
        "robust_transfer.menu.calculate",
        "robust_transfer.deploy.answer",
    ),
    "revision/call": (
        "verification_feedback.revise.construct",
        "model_discovery.protect.choose",
    ),
    "routed/call": (
        "protected_functions.routes.shortlist",
        "protected_functions.routes.graph_guards",
    ),
    "compact/call": (
        "robust_transfer.surgery.direct",
        "robust_transfer.surgery.smaller",
        "robust_transfer.solver.guard",
    ),
    "fallback/call": (
        "robust_transfer.deploy.answer",
        "robust_transfer.deploy.attempt",
    ),
}


class Observer:
    """Record positive evidence only. Missing observations do not prove absence."""

    def __init__(self):
        self.labels = {node.split("::")[1]: tag for tag, node in CASES.items()}
        self.current = None
        self.events = defaultdict(set)
        self.outcomes = {}

    def record(self, frame, event, _arg):
        if event != "call" or frame.f_code.co_name.startswith("<"):
            return
        mod = frame.f_globals.get("__name__", "")
        if not mod.startswith(("scripts.", "autoformalism.")):
            return
        caller = frame.f_back
        source = caller.f_globals.get("__name__", "") if caller else ""
        if caller and source.startswith(("scripts.", "autoformalism.")):
            source += "." + caller.f_code.co_qualname
        else:
            source = "outside"
        self.events[self.current].add((source, mod + "." + frame.f_code.co_qualname))

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        if sys.getprofile() is not None:
            raise RuntimeError("Disable other profilers before this audit")
        self.current = self.labels[item.name] + "/setup"
        sys.setprofile(self.record)
        try:
            yield
        finally:
            sys.setprofile(None)
            self.current = None

    def pytest_runtest_call(self, item):
        self.current = self.labels[item.name] + "/call"

    def pytest_runtest_teardown(self, item):
        self.current = self.labels[item.name] + "/teardown"

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            self.outcomes[self.labels[report.nodeid.split("::")[-1]]] = report.outcome

    def summary(self):
        if self.outcomes != dict.fromkeys(CASES, "passed"):
            raise ValueError("Incomplete branch tests")
        rows = {}
        for phase, required in EXPECT.items():
            actual = self.events[phase]
            invoked = {b.removeprefix("scripts.") for _, b in actual}
            if missing := set(required) - invoked:
                raise ValueError(f"Missing calls during {phase}: {sorted(missing)}")
            rows[phase] = {"required": sorted(required), "edges": sorted(actual)}
        return rows


def run(dest: Path, *, verify=False):
    """Synthetic tests use a stub provider and offline temporary directories."""
    paths = ["tests/test_" + name.replace("::", ".py::") for name in CASES.values()]
    tests = {path: p.sha(Path(path.split("::")[0])) for path in paths}
    plugin = Observer()
    if pytest.main(["-q", "-p", "no:cacheprovider", *paths], plugins=[plugin]) != 0:
        raise ValueError("Synthetic checks failed")
    payload = {
        "tests": tests,
        "script": p.sha(Path(__file__)),
        "observed": plugin.summary(),
    }
    return p.save(dest, payload, verify=verify)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    print(json.dumps({"smoke": run(a.dest, verify=a.verify)}))


if __name__ == "__main__":
    main()
