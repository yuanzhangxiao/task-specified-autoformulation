#!/usr/bin/env python3
"""Do one search of the SINDy autoencoder or the latent ODE on an expansion packet.

``run`` trains all models of the search, keeps the best and seals it. The plan comes
from ``expansion_baselines.py prepare``. JAX has to be importable. It may use one
thread only, so that a search always does the same arithmetic.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from autoformalism.expansion_baselines.hidden_campaign import run


def main() -> None:
    """Run one search and print what came out of it."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("run")
    search.add_argument("--root", type=Path, required=True)
    search.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"  # before JAX loads
    result = run(args.root, args.index)
    shown = ("benchmark_id", "repetition", "status", "validation_normalized_mse")
    print(json.dumps({k: result.get(k) for k in (*shown, "choice", "error")}))


if __name__ == "__main__":
    main()
