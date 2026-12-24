"""Run only the guided condition for the channel-name ablation on ACES."""

import argparse
import hashlib
import json
from pathlib import Path

if __name__ == "__main__":
    # The small GPU bundle is standalone and contains the same worker.py.
    import worker

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("endpoint")
    args = cli.parse_args()
    plan = json.loads((args.root / "plan.json").read_text())
    if (
        plan["guided_launcher"]
        != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    ):
        raise ValueError("Wrong condition or launcher")
    worker.MODES = ("guided",)
    worker.run(args.root, args.endpoint)
