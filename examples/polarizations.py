"""Generate detector-independent frequency-domain polarizations. No sampler or output files."""
import argparse
import numpy as np

from gwpt_cuda import polarizations, template
from gwpt_cuda.waveforms_registry import WAVEFORMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waveform", choices=tuple(WAVEFORMS), default="TaylorF2")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    source = template()["source"]
    if args.waveform == "TaylorF2":
        # Low spins and zero tidal deformabilities for the inspiral model.
        source.update(chirp_mass=1.22, mass_ratio=0.95, a_1=0.01, a_2=0.025,
                      luminosity_distance=100.0)
    frequency = np.arange(20 * 8, 448 * 8 + 1, dtype=float) / 8
    hp, hc = polarizations(frequency, source, waveform=args.waveform, backend=args.backend)
    print(f"{args.waveform} on {args.backend}, {len(frequency)} positive-frequency bins")
    print(f"At {frequency[0]:.1f} Hz, h_plus = {hp[0]:.6e}, h_cross = {hc[0]:.6e}")


if __name__ == "__main__":
    main()
