"""Export projected strain and inverse PSD arrays for use with gwpt pack."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from gwpt_cuda.injection import inject


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, metavar="FILE.npz")
    out = cli.parse_args().out
    cfg = yaml.safe_load(Path(__file__).with_name("hl.yaml").read_text())
    data = inject(cfg["event"], cfg["source"], noise_seed=99)

    # Replace the values below with the matching arrays from your own simulator.
    # Keep the same channel order throughout. Use zero inverse PSD to mask a bin.
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez_compressed(
            stream,
            channels=data["channels"],
            frequency=data["frequency"],
            start_time=data["start_time"],
            trigger_time=data["trigger_time"],
            time_reference=data["time_reference"],
            strain=data["strain"],
            inverse_psd=data["inverse_psd"],
            location=data["location"],
            response=data["response"],
        )
    print(out)


if __name__ == "__main__":
    main()
