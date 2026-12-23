"""Run the registered comparison without opening the generating design or key."""

import argparse
import json
from pathlib import Path

from . import study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("issue", "assess"))
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--issued", help="Externally recorded raw SHA-256 of bank.json")
    p.add_argument("--release", help="Custodian's raw SHA-256 of b-release.json")
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(study.run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
