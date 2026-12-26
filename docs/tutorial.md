# From a simulated signal to posterior samples

[Installation](../README.md) · [中文教程](tutorial.zh-CN.md) · [Examples](../examples/README.md) · [Data conventions](data.md)

Run the commands from the repository root. Choose a fresh path for every output. Save the observation once so that changes in waveform or sampler seed can be studied with the same detector data.

## 1. Choose a waveform and detector network

Use `gwpt list` to see the models and channels. Each of the following commands writes an editable configuration.

```bash
gwpt init v1.yaml --detectors V1 --waveform IMRPhenomD
gwpt init et.yaml --detectors ET --waveform IMRPhenomXHM
gwpt init joint.yaml --detectors ET+LVK --waveform IMRPhenomXPHM
```

| Network | Readout order | Dimension |
|---|---|---|
| Any one of H1, L1, V1, K1, E1, E2, E3 | One readout | 35 |
| HL | H1, L1 | 55 |
| HLV | H1, L1, V1 | 75 |
| LVK or HLVK | H1, L1, V1, K1 | 95 |
| ET | E1, E2, E3 | 75 |
| H1+E2 | H1, E2 | 55 |
| ET+LVK | E1, E2, E3, H1, L1, V1, K1 | 155 |

Join any distinct channels with plus signs or commas. Array order follows the chosen network. Each readout adds ten amplitude and ten phase calibration coefficients to the 15 source coordinates. The three ET readouts belong to a single triangle. The likelihood assumes independent noise across readouts.

`gwpt init --waveform` sets both the injection and recovery models. Edit the YAML to change them independently.

| Setting | Meaning |
|---|---|
| `event` | Channels, geometry, GPS times, band, segment duration and prior bounds |
| `source` | Fifteen parameters of the simulated signal. Use detector-frame solar masses, Mpc, radians and seconds |
| `injection.waveform`, `injection.noise_seed` | Injection model and noise realization. Set the noise seed to `null` for zero noise |
| `run.waveform`, `run.waveform_backend` | Model and waveform backend for inference |
| `run.seed`, `run.steps`, `run.workers` | Sampler seed, number of retained sweeps and CPU waveform workers |

Network templates set the low-frequency cutoff to 10 Hz for ET and 20 Hz elsewhere. The reference frequency is 20 Hz. The examples use short binary black hole signals and design noise spectra. Supply the actual power spectra, masks and calibration model for observations. Check the stationary detector approximation and GPU memory when modeling longer signals.

## 2. Create a reusable observation

```bash
gwpt inject --config joint.yaml -o work/joint.npz
gwpt check --input work/joint.npz
gwpt run work/joint.npz --seed 101 --waveform IMRPhenomXPHM --describe
```

Check the order under `config.detectors`, a dimension of 155 and 10,000 retained sweeps. A preview validates the data and plan. CUDA compilation happens at launch. With `noise_seed: null`, create a new file and use `gwpt check --input work/zero.npz --truth joint.yaml` to inspect the zero-noise residual. The zero-noise check requires unity injected calibration.

## 3. Run and resume

```bash
gwpt run work/joint.npz --seed 101 --waveform IMRPhenomXPHM -o runs/joint-101
```

For a single injection and recovery in one command, use `gwpt run et.yaml -o runs/et`. A YAML carries the run settings. When analyzing an NPZ, pass the desired recovery options again. All three waveform backends use CUDA for the likelihood.

| Options | Waveform generation |
|---|---|
| `--waveform-backend cpu --workers 8` | Eight LALSimulation processes. Portable runs default to four |
| `--waveform-backend cuda` | Native CUDA kernels for both polarizations |
| `--waveform-backend split --gpu-fraction 0.5` | Distribute sources between both backends. The realized share depends on the inputs |

Native waveforms require the 20 Hz bin. The Pv2 native backend requires a lower mass-ratio bound of at least 1/18. Install the `native` extra for D, HM or Pv2 on the GPU. Use `--steps 5000` for a shorter production phase. Choose an even number of at least 64. The options for `--walkers` are 32 and 64, and for `--candidates` they are 512 and 1024.

Press Ctrl+C once and allow the sampler to save a checkpoint. For a paused portable run with a committed checkpoint, resume with

```bash
gwpt run --resume -o runs/joint-101
```

Keep the installed version, input and run settings unchanged. Start a new directory when changing the model or budget.

## 4. Use Python

Inject one signal into H1, V1 and the three ET readouts. The same file can be opened with two recovery models.

```python
from gwpt_cuda import inject, preview, run

path = inject("work/mixed.npz", detectors="H1+V1+ET",
              waveform="IMRPhenomXPHM", noise_seed=123,
              source={"luminosity_distance": 900.0, "mass_ratio": 0.7})
for model in ("IMRPhenomXPHM", "IMRPhenomXP"):
    info = preview(path, waveform=model, seed=2026)
    print(info["config"]["waveform"], info["config"]["dimension"])

# Start sampling in a fresh process before any CUDA initialization.
# report = run(path, out="runs/mixed-xp", waveform="IMRPhenomXP", seed=2026)
```

Python `inject` defaults to zero noise. With `engine="cuda"`, generate the signal in a separate process and read the resulting NPZ in a fresh process. For waveform generation alone, run `python examples/polarizations.py --waveform TaylorF2`. The TaylorF2 interface uses component masses of 1–3 solar masses, aligned spin magnitudes up to 0.05 and zero tidal deformability. The inference prior is designed for binary black holes.

## 5. Analyze external data

* **Bilby.** Pass the populated interferometers and matching event description to `from_interferometers`, as in [from_bilby.py](../examples/from_bilby.py). Choose `bilby-native` geometry. The file preserves detector order, geometry, frequency masks and power spectra.
* **Frequency-domain strain.** See [projected_data.py](../examples/projected_data.py) and [external.yaml](../examples/external.yaml). Provide projected, unwhitened complex strain and a one-sided PSD or inverse PSD. Mask bins with zero inverse PSD. Supply the calibration basis, means and standard deviations together.
* **Prepared H1+L1 events.** Use [gwpt-hl](hl.md) with L1-referenced arrival times. The portable interface uses geocentric times. Conversion requires the propagation delay for the specified sky position.

```bash
python examples/projected_data.py --out work/raw.npz
gwpt pack --config examples/external.yaml --input work/raw.npz -o work/ready.npz
gwpt run work/ready.npz --seed 222 --describe
```

## 6. Read the posterior and compare independent runs

```bash
python examples/posterior.py runs/joint-101 --corner work/joint.pdf
```

Read the status and elapsed time in `REPORT.json` and local diagnostics in `GATE.json`. The axes of `physical` in `DRAWS.npz` are sweep, cold ensemble, walker and parameter. See `SCHEMA.json` for the columns of a portable run. At the default budget, a completed run stores 10,000 × 32 correlated cold draws. Use effective sample sizes to assess Monte Carlo precision.

`NOT_READY` means warmup did not meet the production criteria. `LOCAL_FAIL` means at least one local diagnostic failed. `LOCAL_PASS` applies to a single run. To assess consistency across initial states, add three independent runs to the completed run with seed 101.

```bash
for seed in 102 103 104; do
  gwpt run work/joint.npz --seed "$seed" --waveform IMRPhenomXPHM -o "runs/joint-$seed"
done
gwpt compare runs/joint-101 runs/joint-102 runs/joint-103 runs/joint-104
```

The comparator requires four uninterrupted runs with matching observations, software, waveform, backend and schedule. It uses per-sweep cold ensemble means for rank-normalized R̂ and effective sample sizes. For aligned-spin models, spin azimuths are auxiliary coordinates and do not measure precession.

## 7. How the sampler uses the network

Portable and prepared inputs share the R14 sampling schedule. Four search populations initialize one parallel-tempering ladder. Adaptation of temperatures and proposal distributions ends before production. The ladder starts at eight levels with 32 walkers each and can grow to twelve. Sky proposals use the site zenith for one readout, the longest baseline for networks, and rotations and reflections for the standalone ET triangle. Acceptance uses the likelihood of all selected readouts.
