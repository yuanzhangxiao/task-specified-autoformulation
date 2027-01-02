"""Apply the same shape, level, replay and pairing checks to the supplement."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.joint_admission import outcomes

from . import choose, release

SPEC = outcomes.Protocol(
    release,
    choose.ARMS,
    (
        ("pool", "joint"),
        ("pool", "levels"),
        ("terminal", "pool"),
        ("terminal", "guarded"),
    ),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("base", "custody", "pin", "dest"):
        parser.add_argument("--" + k, required=True, type=str if k == "pin" else Path)
    parser.add_argument("--verify", action="store_true")
    print(outcomes.run(**vars(parser.parse_args()), spec=SPEC))


if __name__ == "__main__":
    main()
