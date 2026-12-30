"""Build offline, auditable tables and per-system trajectory pages after scoring."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.scratch_transfer import report as original

from . import review, statistics

LABELS = {
    "algorithm": "No LLM",
    "algorithm_library": "No LLM + library",
    "frozen": "Frozen hybrid",
    "library": "Complete library",
    "successor": "Original successor",
    "reserve": "Extra library",
    "protected": "Protected LLM",
    "wide_library": "Broader library",
    "wide_llm": "Broader LLM",
    "restart": "Restart control",
    "routed": "Routed repair",
}


def page(name: str, payload: dict) -> bytes:
    path = Path(__file__).parent
    html = (path / (name + ".html")).read_text()
    for key in ("common.css", "common.js"):
        html = html.replace("{{" + key + "}}", (path / key).read_text())
    return original.page(html, payload | {"labels": LABELS})


def _crosscheck(experiments: dict, cohorts: dict):
    """The term funnel must reconcile with the per-policy cost ledger."""
    for arm, scope in (("wide_llm", "all"), ("protected", "ordinary")):
        source = experiments[arm]
        metrics = cohorts[scope]
        for k, j in (
            ("proposal_starts", "language_starts"),
            ("proposal_admitted", "admitted"),
            ("proposed", "kept"),
            ("novel_selected", "kept_novel"),
        ):
            if source[k] != metrics[j]:
                raise ValueError("Inconsistent proposal counts")
    for a, b in (
        ("wide_llm", "wide_library"),
        ("protected", "reserve"),
        ("routed", "restart"),
    ):
        if experiments[a]["starts"] != experiments[b]["starts"]:
            raise ValueError("Unmatched budget")


def build(
    panel: Path,
    base: Path,
    root: Path,
    pin: str,
    output: Path,
    *,
    retrospective: bool = False,
):
    st = review.open_panel(panel, base, root, pin)
    if output.is_symlink() or (output / "system").is_symlink():
        raise ValueError("Invalid report path")
    (output / "system").mkdir(exist_ok=True, parents=True)
    files = {}
    shared = {"retrospective": retrospective, "score": pin}
    systems = []
    for k in sorted(st.roster):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", k):
            raise ValueError("Unsafe presentation key")
        case = review.describe(st, k)
        systems.append(case)
        loc = "system/" + k + ".html"
        files[loc] = original._put(output / loc, page("detail", case | shared))
    table = sorted(
        (review.summary_table(c) for c in systems), key=lambda e: -e["frozen"]
    )
    individual = [r for c in systems for r in review.diagnostic_table(c)]
    for stem, rows in (("systems", table), ("decisions", individual)):
        filename = stem + ".csv"
        files[filename] = original._put(output / filename, original._csv(rows))
    cohorts = review.cohorts(systems)
    _crosscheck(st.train["costs"], cohorts)
    files["cohorts.json"] = ids.write(
        output / "cohorts.json", {"scores": pin, "groups": cohorts}
    )[ids.DIGEST]
    # Keep all major attribution contrasts. Details contain the full event ledger.
    summary = st.scores["summary"]
    overview = {
        **shared,
        "table": table,
        "arms": summary["arms"],
        "differences": summary["comparisons"],
        "contrasts": [a + "-" + b for a, b in statistics.PAIRS],
        "order": list(LABELS),
        "cohorts": cohorts,
        "effort": st.train["costs"],
        "families": len(set(st.scores["families"].values())),
    }
    files["index.html"] = original._put(
        output / "index.html", page("overview", overview)
    )
    seal = ids.write(output / "manifest.json", shared | {"files": files})[ids.DIGEST]
    return {
        "review": seal,
        "systems": len(systems),
        "decisions": len(individual),
        "entry": str(output / "index.html"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("panel", "base", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin")
    parser.add_argument("output", type=Path)
    parser.add_argument("--retrospective", action="store_true")
    opts = parser.parse_args()
    print(json.dumps(build(**vars(opts)), sort_keys=True))


if __name__ == "__main__":
    main()
