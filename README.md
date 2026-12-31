# GWPT-CUDA

[![arXiv:2612.47196](https://img.shields.io/badge/arXiv-2612.47196-B31B1B.svg)](https://arxiv.org/abs/2612.47196)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](#install)
[![CUDA 12](https://img.shields.io/badge/CUDA-12-568500.svg)](#install)
[![License: GPL-2.0-or-later](https://img.shields.io/badge/License-GPL--2.0--or--later-555555.svg)](LICENSE)

**Bayesian inference for binary black hole mergers on a single NVIDIA GPU.**

GWPT-CUDA is a Python library for gravitational-wave parameter estimation. It uses parallel-tempered Markov chain Monte Carlo and batches proposals across temperatures. Native CUDA kernels compute detector responses and evaluate the network likelihood in double precision on the full analysis frequency grid. Waveforms can be generated on the CPU, the GPU, or both.

[中文](README.zh-CN.md) · [Install](#install) · [Tutorial](docs/tutorial.md) · [Examples](examples/README.md) · [Input format](docs/data.md) · [Prepared H1 + L1 data](docs/hl.md) · [Citation](#citation)

## Paper

**[Rapid Gravitational-Wave Inference with Batched Parallel Tempering](https://arxiv.org/abs/2612.47196)**<br>
Hengyu Wu, Tonghua Liu, Cheng-Gang Shao, Shuo Cao, Bing Sun, Marek Biesiada, and Kai Liao (2026).

[arXiv:2612.47196](https://arxiv.org/abs/2612.47196) · [PDF](https://arxiv.org/pdf/2612.47196) · [BibTeX](CITATION.bib) · [DOI](https://doi.org/10.48550/arXiv.2612.47196)

We reanalyzed five binary black hole mergers from GWTC-5.0 using a multicore CPU and a single GeForce RTX 4070 SUPER. Each 55-dimensional analysis took **20.5–23.8 minutes**, including initialization, warmup, and 10,000 production iterations.

<p align="center">
  <a href="https://arxiv.org/pdf/2612.47196#page=2">
    <img src="docs/figures/framework.svg" width="560" alt="Proposals from eight temperatures are batched for CPU waveform generation and GPU likelihood evaluation. After local updates and swaps, the cold chain supplies posterior samples.">
  </a>
</p>

**Figure 1.** At each half step, 16 walkers at each of eight temperatures propose new states. When all 128 proposals require new waveforms, the CPU generates them in parallel and the GPU evaluates the network likelihood for the entire batch in one call.

## Install

Use Linux with Python 3.11 and a CUDA 12 environment including a compatible driver, NVRTC and cuFFT. From the repository root, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[cuda]'
gwpt list
```

| Installation | Use |
|---|---|
| `python -m pip install .` | Generate CPU waveforms, prepare observations, preview plans and read posteriors |
| `python -m pip install '.[cuda]'` | Sample with any of the seven models using CPU waveforms. Also enables native XPHM, XP, XHM, XAS and TaylorF2 waveforms |
| `python -m pip install '.[native,bilby]'` | Add BBHx for native D, HM and Pv2, plus Bilby integration. Includes CUDA support |

## First analysis

Create an editable configuration for the two LIGO detectors, simulate one observation, and inspect the plan. These three steps can run on the CPU.

```bash
gwpt init event.yaml --detectors HL --waveform IMRPhenomXPHM
gwpt inject --config event.yaml -o work/signal.npz
gwpt run work/signal.npz --seed 42 --describe
```

Start the analysis on a GPU and summarize a completed chain.

```bash
gwpt run work/signal.npz --seed 42 -o runs/hl
python examples/posterior.py runs/hl --corner work/hl.pdf
```

A YAML file carries both the simulation and run settings. An NPZ stores the observation. When starting from NPZ, specify the recovery model explicitly if it differs from the default IMRPhenomXPHM.

## Python

This example uses one simulated observation for the Einstein Telescope and four ground-based interferometers. The first seed controls detector noise and the second controls the sampler.

```python
from gwpt_cuda import inject, preview, run

data = inject("work/joint.npz", detectors="ET+LVK", waveform="IMRPhenomXHM",
              source={"chirp_mass": 31.0, "mass_ratio": 0.8}, noise_seed=7)
options = dict(seed=101, waveform="IMRPhenomXHM", waveform_backend="cpu")
print(preview(data, **options)["config"])
result = run(data, out="runs/joint", **options)
print(result["status"], result["retained"])
```

Run sampling in a fresh Python process before initializing CUDA. The default CPU waveform pool starts before the native CUDA likelihood. A CPU-only preview stops after `preview`.

## Waveforms and networks

| Signal model | Available waveforms |
|---|---|
| Precessing with higher modes | IMRPhenomXPHM |
| Precessing | IMRPhenomXP, IMRPhenomPv2 |
| Aligned spins with higher modes | IMRPhenomXHM, IMRPhenomHM |
| Aligned spins | IMRPhenomXAS, IMRPhenomD |
| Inspiral polarizations only | [TaylorF2](examples/polarizations.py), low spins and zero tides |

Choose any ordered combination of **H1, L1, V1, K1, E1, E2, E3**. Here `LVK` expands to H1+L1+V1+K1 and `ET` to the three triangular readouts. Each readout adds 20 calibration parameters to 15 source coordinates. See [network.py](examples/network.py) for single-site, mixed-network and cross-model examples.

## Sampling and diagnostics

The default R14 schedule used for the r29 analyses starts with 8 temperatures, adapts up to 12 during warmup and uses 32 walkers per temperature. It retains 10,000 cold sweeps after warmup. Use `--steps` to change this budget. The [tutorial](docs/tutorial.md) covers the sky proposals for each network, checkpoints, independent runs and interpretation of the diagnostics.

Use [Bilby data](examples/from_bilby.py) or [conditioned detector strain](examples/projected_data.py) to analyze your own signals. For L1-referenced H1+L1 inputs, use the separate [prepared-event interface](docs/hl.md).

## Citation

If you use GWPT-CUDA in your research, please cite [Rapid Gravitational-Wave Inference with Batched Parallel Tempering](https://arxiv.org/abs/2612.47196). Please also credit the waveform models and data sources you use.

[BibTeX](CITATION.bib) · [DOI 10.48550/arXiv.2612.47196](https://doi.org/10.48550/arXiv.2612.47196)

```bibtex
@misc{wu2026rapidgravitationalwaveinferencebatched,
  title         = {Rapid Gravitational-Wave Inference with Batched Parallel Tempering},
  author        = {Hengyu Wu and Tonghua Liu and Cheng-Gang Shao and
                   Shuo Cao and Bing Sun and Marek Biesiada and Kai Liao},
  year          = {2026},
  eprint        = {2612.47196},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM},
  doi           = {10.48550/arXiv.2612.47196},
  url           = {https://arxiv.org/abs/2612.47196}
}
```

---

[GPL-2.0-or-later](LICENSE) · [Attribution](NOTICE) · [Citation metadata](CITATION.cff)
