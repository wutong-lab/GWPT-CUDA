"""Convert a set of Bilby interferometers into a portable observation."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from gwpt_cuda.bilby_io import from_interferometers
from gwpt_cuda.injection import bilby_signal
from gwpt_cuda.observation import event, grid, save, source_vector


def simulate_ifos(spec, source):
    """Create a zero-noise ET + LVK observation for this example."""
    import bilby

    ifos = bilby.gw.detector.InterferometerList(["ET", "H1", "L1", "V1", "K1"])
    signal = bilby_signal(spec, source_vector(source, spec))
    sample_rate = 1024
    bins = np.rint(grid(spec) * spec["duration"]).astype(int)
    for d, h, low in zip(ifos, signal, spec["f_min"].values(), strict=True):
        d.minimum_frequency = low
        d.maximum_frequency = spec["f_max"]
        spectrum = np.zeros(int(spec["duration"] * sample_rate) // 2 + 1, complex)
        spectrum[bins] = h
        d.set_strain_data_from_frequency_domain_strain(
            spectrum,
            sampling_frequency=sample_rate,
            duration=spec["duration"],
            start_time=spec["start_time"],
        )
    return ifos


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, metavar="FILE.npz")
    out = cli.parse_args().out
    cfg = yaml.safe_load(Path(__file__).with_name("bilby.yaml").read_text())
    spec = event(cfg["event"])
    # For existing data, use your own populated interferometers and matching event.
    ifos = simulate_ifos(spec, cfg["source"])
    save(out, from_interferometers(ifos, spec))
    print(out)


if __name__ == "__main__":
    main()
