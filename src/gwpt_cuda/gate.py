"""Retained-sample diagnostics and the gwpt-gate command."""
import argparse
import json
from pathlib import Path

import numpy as np

from .runner import primary_gate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gwpt-gate")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--min-bulk-ess", type=float, default=1000.)
    parser.add_argument("--min-spin-sweep-ess", type=float, default=100.)
    parser.add_argument("--max-rhat", type=float, default=1.03)
    parser.add_argument("--max-split-half", type=float, default=.5)
    args = parser.parse_args(argv)
    with np.load(args.run / "DRAWS.npz", allow_pickle=False) as data:
        physical = data["physical"]
    if physical.ndim == 3:
        physical = physical[:, None]
    result = primary_gate(physical, args.min_bulk_ess, args.max_rhat,
                          args.max_split_half, args.min_spin_sweep_ess)
    if args.out:
        from ._backend.generic_model import write
        write(args.out, result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
