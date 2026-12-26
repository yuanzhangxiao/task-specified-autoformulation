"""Package the public development comparison and reproduce its scores offline.

Standard library only. Run from this checkout to build, or use --verify on
an existing ZIP. The audit digest is supplied separately by the reader.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

TABLES = (
    "events",
    "systems",
    "previous",
    "prior_hybrid",
    "matched",
    "fitting",
    "graphs",
    "nominations",
    "requirements",
)
DOCS = (
    "PHASE_C_JOINT_CONSTRUCTION_PLAN.md",
    "PHASE_C_JOINT_FITTING_PLAN.md",
    "PHASE_C_JOINT_CONSTRUCTION_RESULTS.md",
    "PHASE_C_JOINT_CONSTRUCTION_REPLAY.md",
)
MANIFEST = "SHA256SUMS"


def unpack_record(data: bytes, pin: str) -> dict:
    """Check a canonical sealed object against an external commitment."""
    rec = json.loads(data)
    if (
        rec.pop("artifact_sha256") != pin
        or sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest() != pin
    ):
        raise ValueError("Content differs from its commitment")
    return rec


def error(obs: dict, curve: dict, sd: dict) -> dict[str, float]:
    """Divide post-start errors by the training variances, one target at a time."""
    if not obs or not obs.keys() == curve.keys() == sd.keys():
        raise ValueError("Wrong output set")
    per = {}
    for k, y in obs.items():
        pred = curve[k]
        if (
            len(y) < 2
            or len(pred) != len(y)
            or y[0] != pred[0]
            or not 0 < sd[k] < math.inf
        ):
            raise ValueError("Bad start, length or scale")
        per[k] = math.fsum(
            (a - b) ** 2 for a, b in zip(y[1:], pred[1:], strict=True)
        ) / ((len(y) - 1) * sd[k] ** 2)
        if not math.isfinite(per[k]):
            raise ValueError("Nonfinite score")
    return per


def agree(actual: float, expected: float):
    if not math.isclose(actual, expected, rel_tol=2e-12, abs_tol=1e-27):
        raise ValueError("Inconsistent score")


def check_scores(files: dict[str, bytes], pin: str) -> dict:
    """Verify each curve, identifier, target error and aggregate in the viewer."""
    audit = unpack_record(files["audit.json"], pin)
    review = unpack_record(files["review.json"], audit["pins"]["review"])
    eq = unpack_record(files["equations.json"], review["inputs"])
    marker = '<script type="application/json" id="raw">'
    page = files["REPORT.html"].decode()
    data = json.loads(page.split(marker, 1)[1].split("</script>", 1)[0])
    if any(data[k] != audit[k] for k in ("pins", "stats")):
        raise ValueError("Different report and numerical summary")
    rows = {}
    for x in csv.DictReader(io.StringIO(files["events.csv"].decode())):
        k = x["system"], x["policy"], x["event"]
        if k in rows:
            raise ValueError("Duplicated forecast")
        rows[k] = x
    n = len(rows)
    systems = data["systems"]
    if {s["key"] for s in systems.values()} != eq["tasks"].keys():
        raise ValueError("Mismatched equation systems")
    for policy, summary in audit["stats"]["table"].items():
        means = []
        for name, item in summary["systems"].items():
            spec = systems[name]
            src = eq["tasks"][spec["key"]]
            slot = item["model"]
            if (
                spec["choice"][policy]["key"] != slot
                or spec["hypotheses"][slot]["equations"]
                != src["equations"][slot]["render"]
            ):
                raise ValueError("Wrong displayed equation")
            errors = []
            for q in spec["forecast"]:
                key = name, policy, q["name"]
                row = rows.pop(key)
                if row["served"] != slot or row["fallback"] != "False":
                    raise ValueError("This report requires primary forecasts")
                parts = error(
                    q["measurements"], q["models"][slot], src["settings"]["sd"]
                )
                csv_parts = json.loads(row["per_output"])
                if parts.keys() != csv_parts.keys():
                    raise ValueError("Wrong target scores")
                for t, value in parts.items():
                    agree(value, csv_parts[t])
                nmse = statistics.fmean(parts.values())
                agree(nmse, float(row["validation_nmse"]))
                agree(nmse, spec["nmse"][policy][q["name"]])
                errors.append(nmse)
            means.append(statistics.fmean(errors))
            agree(means[-1], item["validation"])
        agree(statistics.fmean(means), summary["mean"])
    if rows:
        raise ValueError("Unexpected forecasts")
    return {
        "systems": len(systems),
        "policy_event_scores": n,
        "validation_events": sum(len(s["forecast"]) for s in systems.values()),
    }


def checksums(files: dict[str, bytes]) -> bytes:
    return "".join(
        f"{sha256(b).hexdigest()}  {k}\n" for k, b in sorted(files.items())
    ).encode()


def fileset(root: Path, reviewer: Path) -> dict[str, bytes]:
    """Explicit public allowlist. Exclude proposal caches and other work files."""
    docs = Path(__file__).resolve().parents[2] / "docs"
    source = {
        k: root / k
        for k in ["REPORT.html", "audit.json", *(t + ".csv" for t in TABLES)]
    }
    source.update({f"docs/{k}": docs / k for k in DOCS})
    source["equations.json"] = root / "review" / "equations.json"
    source["review.json"] = reviewer / "review.json"
    source["docs/ASSESSMENT-PLAN.md"] = reviewer / "ASSESSMENT-PLAN.md"
    source["docs/REVIEW.md"] = reviewer / "REVIEW.md"
    if any(not f.is_file() or f.is_symlink() for f in source.values()):
        raise ValueError("Missing or symbolic file in archive")
    return {k: p.read_bytes() for k, p in source.items()}


def pack(files: dict[str, bytes]) -> bytes:
    """Reproducible names, permissions, bytes, order and timestamps."""
    target = io.BytesIO()
    with ZipFile(target, "w") as z:
        for k, value in sorted((files | {MANIFEST: checksums(files)}).items()):
            info = ZipInfo(k)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value, compress_type=ZIP_DEFLATED, compresslevel=9)
    return target.getvalue()


def verify(blob: bytes, pin: str) -> dict:
    """No extraction or execution of report contents."""
    with ZipFile(io.BytesIO(blob)) as z:
        if (
            len(set(z.namelist())) != len(z.namelist())
            or sum(v.file_size for v in z.infolist()) > 32_000_000
        ):
            raise ValueError("Oversized or ambiguous archive")
        files = {k: z.read(k) for k in z.namelist()}
    if files.pop(MANIFEST) != checksums(files):
        raise ValueError("Archive contents changed")
    return {**check_scores(files, pin), "archive_sha256": sha256(blob).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("audit")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--build", type=Path, nargs=2, metavar=("OUTPUT", "REVIEWER"))
    source.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.build:
        blob = pack(fileset(*a.build))
        verify(blob, a.audit)
        if a.archive.exists():
            if a.archive.read_bytes() != blob:
                raise ValueError("Choose a fresh archive name for a modified report")
        else:
            with a.archive.open("xb") as f:
                f.write(blob)
    print(json.dumps(verify(a.archive.read_bytes(), a.audit), sort_keys=True))


if __name__ == "__main__":
    main()
