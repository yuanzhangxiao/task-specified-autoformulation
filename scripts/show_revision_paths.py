"""Render a local read-only explorer from the verified explanation ledgers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read


def _data(root: Path) -> dict:
    """Include only paths, decisions and measurements. Never load benchmark assets."""
    index = sealed_read(root / "index.json")
    if (
        index["protocol"] != "describe-revision-paths-1"
        or index["post_selection_only"] is not True
        or index["causal_attribution"] is not False
    ):
        raise ValueError("Require a post-selection explanation ledger")
    out = {}
    for label, digest in index["labels"].items():
        parts = label.split("/")
        if len(parts) != 2 or not all(
            t.replace("-", "_").isidentifier() for t in parts
        ):
            raise ValueError("Invalid panel label")
        row = sealed_read(root / label / "paths.json")
        if row["artifact_sha256"] != digest or row["summary"] != index["summary"]:
            raise ValueError("Unbound explanation")
        history = row["current_history"]
        out[label] = {
            "current": (row["current_graph"] or {}).get("equations", {}),
            "optional": (row["revision_graph"] or {}).get("equations", {}),
            "events": row["omitted_training"]["events"],
            "changed": (row["revision_vs_control"] or {}).get("edited_equations", []),
            "history": {k: v for k, v in history.items() if k != "feature_warnings"},
            "reason": row["reason"],
            "trial": row["optional_study"]["status"],
        }
    if not out:
        raise ValueError("Missing labels")
    return out


def render(root: Path) -> Path:
    """Write a portable HTML report with no network requests or external libraries."""
    payload = json.dumps(_data(root), allow_nan=False, separators=(",", ":"))
    path = root / "REPORT.html"
    path.write_text(PAGE.replace("MODEL_RECORDS", payload.replace("<", r"\u003c")))
    return path


PAGE = Path(__file__).with_suffix(".html").read_text()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(render(parser.parse_args().root))
