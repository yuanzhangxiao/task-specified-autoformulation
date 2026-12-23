"""Common training inputs for the paired comparisons. No outcome store here."""

from __future__ import annotations

from pathlib import Path

from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol
from scripts.formal_evaluation import freeze
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import connected, predict, run

CONFIG = ids.PROJECT / "configs/phase_c_ablations_v1.json"
ROOT = Path("output/formal-position-20261222")
METHOD = Path("output/formal-freeze-20261223/main/method")
OUTPUT = Path("output/formal-ablations-20261223")
ORION = Path("output/orion-controls-20261223")


def controls() -> dict:
    plan = read_json(CONFIG)
    if plan["protocol"] != "formal-controls-1":
        raise ValueError("Unknown ablation design")
    return plan


def sources(*parts: str) -> dict:
    """Pin only dependencies of this stage, including the registration."""
    return {
        "design": ids.sha(CONFIG),
        **{
            s: ids.sha(Path(__file__).with_name(s + ".py"))
            for s in ("__init__", "design", *parts)
        },
    }


def method(base: Path = METHOD) -> dict:
    plan = controls()
    primary = freeze.load(base, plan["primary_method"])
    ids.check(primary["manifest"], plan["source_manifest"])
    return primary


def roster(root: Path, primary: dict) -> dict:
    """Check the actual construction inputs against the sealed primary."""
    base = root / "run"
    dest = base / "connected"
    refs, _, cfg = connected.settings(base, root / "compiled")
    pin = cold.check_plan(dest, cfg, connected.identity())
    manifest = ids.read(dest / "manifest.json", controls()["source_manifest"])
    if (
        manifest != primary["manifest"]
        or pin != manifest["plan"]
        or primary["models"] != ids.sha(dest / "MODELS.zip")
        or refs.keys() != manifest["tasks"].keys()
        or refs.keys() != primary["tasks"].keys()
    ):
        raise ValueError("Insufficient or mismatched training receipts")
    return {
        k: {"ref": ref, "spec": manifest["tasks"][k], "plan": pin}
        for k, ref in refs.items()
    }


def case(root: Path, name: str, info: dict) -> tuple[Path, dict, dict]:
    """Authenticate the saved slots and selected rule before using a checkpoint."""
    origin = root / "run/connected"
    ref, spec = info["ref"], info["spec"]
    tag = ref["public"]
    folder, key = protocol.assignment(origin, info["plan"], ref)
    saved, item, _, _ = predict.load(origin / tag, spec["selection"])
    decision = run.check_folder(folder, key, saved["revision"])
    res = decision["result"]
    if (
        tag != spec["public"]
        or decision["public"] != tag
        or item["order"] != spec["order"]
        or item["public"] != tag
        or item[ids.DIGEST] != spec["original"]
        or saved["primary"] != (res["rule"] if res else None)
        or saved["graph"] != (res["graph"] if res else decision["original_graph"])
        or (
            res
            and res["effort"] != run.budget(decision["prefix"]["slots"] + res["slots"])
        )
    ):
        raise ValueError("Different choice, parent or fitting record")
    return folder, decision, saved


def experiment(primary: dict, policy: str) -> dict:
    return {
        "primary": primary[ids.DIGEST],
        "manifest": primary["manifest"][ids.DIGEST],
        "training": content_hash([s["training"] for s in primary["tasks"].values()]),
        "policy": policy,
    }
