"""Compare two locked feedback panels on fitting schedules and generic probes only."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_release import locks, release
from scripts.orion_cycles.model import identity

from .audit import audit


def frozen(root):
    """Only open plan and decision receipts. No prediction or scoring artifacts."""
    bound = sealed_read(root / "decisions.json")
    plan = sealed_read(root / "plan.json")
    if bound["plan"] != plan["artifact_sha256"]:
        raise ValueError("Invalid fitting panel receipt")
    return bound, plan["config"]["public"]


def load_model(root, lock, name, key, fold):
    record = sealed_read(root / name / key / "decision.json")
    data = record["value"]
    if (
        record["plan"] != lock["plan"]
        or data["public"] != fold["public"]
        or content_hash(data) != lock["records"][name][key]
    ):
        raise ValueError("Incompatible model decision")
    return data["models"]["stable"]


def implementation():
    return (
        identity()
        | {
            "pressure/" + p.name: content_hash(p.read_text())
            for p in sorted(Path(__file__).parent.glob("*.py"))
        }
        | {
            m.__name__: content_hash(Path(m.__file__).read_text())
            for m in (
                parents,
                release,
                release.orion_training,
                release.orion_complements,
                release.panel,
            )
        }
    )


def run(paths, first, second, root):
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in [*paths, first, second]
    ):
        raise ValueError("Use a separate audit directory")
    with _lock(root):
        a, folds = frozen(first)
        b, other = frozen(second)
        names = sorted(p.name for p in paths)
        if folds != other or sorted(folds) != names:
            raise ValueError("Need all original packets on matching folds")
        config = {
            "first": a["artifact_sha256"],
            "second": b["artifact_sha256"],
            "names": names,
        }
        code = implementation()
        pin = locks.pin(root, config, code)
        output = {}
        for path in sorted(paths):
            name = path.name
            output[name] = {}
            for key, fold in sorted(folds[name].items()):
                m = load_model(first, a, name, key, fold)
                n = load_model(second, b, name, key, fold)
                requests = [inputs(e) for e in parents.complement(path, fold)[1]]
                bind = content_hash([pin, name, key, requests])

                def evaluate(left=m, right=n, design=requests):
                    return {
                        str(f): audit(left, right, design, factor=f) for f in (2, 4)
                    }

                result = locks.stage(root / name, key, bind, evaluate)
                output[name][key] = result
                print(name, key, content_hash(result), flush=True)
        if code != implementation():
            raise ValueError("Changing numerical audit")
        return sealed_write(root / "pressure.json", {"plan": pin, "records": output})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["first", "second", "root"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("public", type=Path, nargs="+")
    args = parser.parse_args()
    print(run(args.public, args.first, args.second, args.root)["artifact_sha256"])


if __name__ == "__main__":
    main()
