"""Check the signature of the round that drew the final test, without any relay.

    python -m pip install "py_ecc>=8"
    python -m scripts.benchmark_expansion.check_round commitment.json

The command that draws the test compares two relays. This one needs neither of them. It
takes some seconds. See :mod:`autoformalism.benchmarks.expansion.beacon`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.benchmarks.expansion import beacon
from scripts.benchmark_expansion.lock_schedules import read_commitment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("commitment", type=Path)
    try:
        origin = read_commitment(parser.parse_args().commitment)["drawn_from"]
        if origin is None:
            raise ValueError("a rehearsal is not drawn from a public random number")
        number = origin["value"]["round"]
        if not beacon.signed(origin["value"]):
            raise ValueError(f"the signature of round {number} is not valid")
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(f"round {number} of {beacon.NAME} is signed with the key of its chain")


if __name__ == "__main__":
    main()
