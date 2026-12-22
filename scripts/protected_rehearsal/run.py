"""One public construction followed by a fixed schedule of protected revisions."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import orion_response_fit
from scripts.coupled_revision import protocol, records, review, trial
from scripts.coupled_revision import run as coupled
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.phase_c_run import evidence, portable, realize, suite
from scripts.shape_screen import assemble

from . import policy, response, search, shapes, wiring

PLAN = Path("docs/PHASE_C_PROTECTED_REHEARSAL_PLAN.md")
STAGES = ("parent", "refit", "expanded", "simple", "final")
PARTS = (
    "__init__",
    "run",
    "policy",
    "response",
    "search",
    "shapes",
    "nominate",
    "wiring",
)


def identity(*extra: str) -> dict:
    """Only the implementation of this and previous stages enters this pin."""
    return {
        "coupled": coupled.identity(),
        "utilities": records.sources("effort", "records"),
        "solver": content_hash(Path(orion_response_fit.__file__).read_text()),
        "implementation": {
            n: content_hash(Path(__file__).with_name(n + ".py").read_text())
            for n in (*PARTS, *extra)
        },
    }


def construct(root: Path, public: Path, workers: int) -> dict:
    """No pretrained parent or archive is needed on a clean run."""
    packets = sorted(x for x in public.iterdir() if x.is_dir())
    if not packets or workers < 1:
        raise ValueError("Expected public packet directories and positive worker count")
    work, source = root / "construction", root / "source"
    cold.separate(work, [public])
    cold.separate(source, [public])
    suite.run(work, packets, workers)
    portable.run(work, packets)
    return assemble.freeze(source, work / "portable", public, workers)


def settings(root: Path) -> tuple[dict, dict]:
    parents = assemble.index(root / "source")
    refs = parents["tasks"]
    if not refs or len({r["public"] for r in refs.values()}) != len(refs):
        raise ValueError("Require distinct public packets")
    return refs, {
        "inputs": parents["artifact_sha256"],
        "policy": content_hash(PLAN.read_text()),
        "stages": list(STAGES),
        "slots": [8, 6, 2, 4],
        "max_calls_per_slot": trial.LIMIT,
    }


def budget(log: list[dict]) -> dict:
    """Count actual solver requests separately from ranking and numerical audits."""
    buckets = {"refit": 8, "expand": 6, "focused": 2, "route": 4}
    if len({x["tag"] for x in log}) != len(log):
        raise ValueError("Duplicate fitting slot")
    out = {}
    for key, cap in buckets.items():
        batch = [x for x in log if x["tag"].startswith(key)]
        if len(batch) > cap or any(
            type(x["calls"]) is not int
            or not 0 <= x["calls"] <= trial.LIMIT
            or len(x["audits"]) > 3
            for x in batch
        ):
            raise ValueError("Exceeded revision budget")
        out[key] = {
            "slots": len(batch),
            "attempts": sum(x["calls"] > 0 for x in batch),
            "calls": sum(x["calls"] for x in batch),
            "audits": sum(len(x["audits"]) for x in batch),
            "integrations": sum(x.get("integrations", 0) for x in batch),
            "derivative_replays": sum(x.get("derivative_replays", 0) for x in batch),
        }
    if sum(x["slots"] for x in out.values()) != len(log):
        raise ValueError("Unrecognized slot group")
    return out


def retain(record: dict, proof: dict, why: str) -> dict:
    """An unavailable adapter or unresolved integration retains the original plan."""
    original = evidence.audit(proof, record)
    return {
        "status": "unchanged",
        "reason": why,
        "stages": {},
        "slots": [],
        "effort": budget([]),
        "recovery": {"outcome": "revision_unavailable", "focus": None},
        "original_graph": original,
        "final_graph": original,
    }


def select(study: shapes.Study, proof: dict, folder: Path, key: str) -> dict:
    """Accept compiled roles and a numerical system. No packet name enters search."""
    try:
        grid = study.grid()
        job = search.Search(study, folder, key, grid)
        base = job.save("starting-model", None, lambda: search.origin(study, grid))
    except ArithmeticError as e:
        return retain(study.record, proof, str(e))
    graph = evidence.audit(proof, study.record)
    stages, slots, refs, screen = search.equations(job, base)
    final, attempts, recovery = response.recover(job, proof, refs)
    slots.extend(attempts)
    stages["final"] = final
    active = graph
    if final.get("route"):
        active = wiring.admissible(
            study.team, study.record, proof, final["route"], recovery["focus"]["target"]
        )
    for old in refs:
        a, b = old["review"]["report"], final["review"]["report"]
        if review.lost(a, b) or shapes.lost(a, b):
            raise ValueError("Lost a committed success")
    if final["id"] != refs[-1]["id"] and policy.guard(
        final["review"], refs, focus=recovery["focus"]
    ):
        raise ValueError("Unverified repair")
    return {
        "status": "assessed",
        "grid": grid,
        "stages": stages,
        "anchors": [r["id"] for r in refs],
        "effort": budget(slots),
        "slots": slots,
        "profiles": screen,
        "recovery": recovery,
        "original_graph": graph,
        "final_graph": active,
    }


def case(root: Path, public: Path, name: str, ref: dict):
    """Verify both numerical and textual inputs at every operation boundary."""
    record, rows, expected = assemble.load(root / "source", public, name, ref)
    text, _ = assemble.read_public(public / name, ref["public"])
    if len(rows) != ref["count"]:
        raise ValueError("Incomplete training events")
    proof = evidence.constraints(text, rows)
    supported = "variables" in record["equations"] or record["method"] in {
        "balance",
        realize.LOOP,
        realize.GAIN,
    }
    study = shapes.Study.make(record, rows, expected) if supported else None
    return record, rows, proof, study


def receipts(folder: Path) -> dict:
    return {
        p.stem: sealed_read(p)["artifact_sha256"]
        for p in sorted(folder.glob("*.json"))
        if p.stem != "decision"
    }


def check_folder(folder: Path, key: str, expected: str | None = None) -> dict:
    saved = sealed_read(folder / "decision.json")
    if saved["key"] != key or (
        expected is not None and saved["artifact_sha256"] != expected
    ):
        raise ValueError("Swapped decision")
    if saved["receipts"] != receipts(folder):
        raise ValueError("Missing or extra fit receipts")
    return saved


def _job(root, public, name, ref, pin):
    record, rows, proof, study = case(root, public, name, ref)
    folder, key = protocol.assignment(root / "revision", pin, ref)
    with _lock(folder):
        if (folder / "decision.json").exists():
            check_folder(folder, key)
        value = (
            select(study, proof, folder, key)
            if study is not None
            else retain(record, proof, "unavailable_equation_adapter")
        )
        # Re-adjudicate the same cached checkpoints on resume.
        document = {
            "key": key,
            "public": ref["public"],
            "events": [r["trajectory_id"] for r in rows],
            "evidence": proof,
            "receipts": receipts(folder),
            **value,
        }
        saved = sealed_write(folder / "decision.json", locks.plain(document))
    print("selected", name, value["recovery"]["outcome"], flush=True)
    return saved["artifact_sha256"]


def revise(root: Path, public: Path, workers: int = 1) -> dict:
    dest = root / "revision"
    cold.separate(dest, [public])
    refs, config = settings(root)
    with _lock(dest):
        code = identity()
        pin = locks.pin(dest, config, code)
        tasks = execute(
            _job, {n: (root, public, n, ref, pin) for n, ref in refs.items()}, workers
        )
        if code != identity() or (refs, config) != settings(root):
            raise ValueError("Changed code or training roster")
        return sealed_write(dest / "manifest.json", {"plan": pin, "tasks": tasks})


def roster(root: Path) -> tuple[dict, dict]:
    refs, config = settings(root)
    dest = root / "revision"
    pin = cold.check_plan(dest, config, identity())
    manifest = sealed_read(dest / "manifest.json")
    if manifest["plan"] != pin or manifest["tasks"].keys() != refs.keys():
        raise ValueError("Revision roster differs")
    return refs, manifest


def load(root: Path, ref: dict, manifest: dict, name: str) -> dict:
    folder, key = protocol.assignment(root / "revision", manifest["plan"], ref)
    return check_folder(folder, key, manifest["tasks"][name])
