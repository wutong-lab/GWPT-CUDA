# Data interface

Use a single portable NPZ for all independent chains targeting the same data. The sampler uses the detector arrays and observation metadata. It does not use the source truth to initialize or train proposals.

## Three input paths

1. Use `gwpt inject --config examples/hl.yaml --out data/hl.npz` for a simulated BBH. Omit injection.noise_seed or set it to null for zero noise. An integer seed gives independent stationary Gaussian frequency-domain noise with per-quadrature variance duration × PSD / 4. The channel ID fixes each noise stream. The demonstration PSDs are obtained from LALSimulation at runtime (aLIGOZeroDetHighPower, AdvVirgo, KAGRA and EinsteinTelescopeP1600143). Explicitly choose your own PSDs for a science analysis.
2. Use `gwpt_cuda.bilby_io.from_interferometers(ifos, event)` for populated Bilby interferometers. See [the full example](../examples/from_bilby.py). Readout aliases ET1, ET2 and ET3 map to E1, E2 and E3. The adapter reads each interferometer's current complex strain, frequency mask, one-sided PSD array, vertex and tensor. It checks detector order, start time, duration and Fourier bins. Fixed antenna reference times are unsupported. If data have already been injected, pass the existing objects and skip all example signal generation.
3. For detector data produced by another program, prepare a raw NPZ with the fields below. Pass it to `gwpt pack` with an event-only YAML. It supports other simulation codes and properly conditioned observations. Data conditioning, PSD estimation and time-domain FFTs are the caller's responsibility.

```bash
python examples/projected_data.py --out raw.npz
gwpt pack --config examples/external.yaml --input raw.npz --out ready.npz
gwpt check --input ready.npz
gwpt run --input ready.npz --seed 123 --waveform IMRPhenomXP --out runs/xp --describe
```

## Running from a wheel

Start with `gwpt init event.yaml`. The built-in examples are hl (55 dimensions), et (75) and single (35). Use `--example et` or `--example single` to choose another template. All contain a specified noise realization and run seed. The example PSDs and calibration widths are illustrative.

| Input | Preview command | Python equivalent |
|---|---|---|
| Simulated event | `gwpt run event.yaml --describe` | `preview("event.yaml")` |
| Portable observation | `gwpt run signal.npz --seed 101 --describe` | `preview("signal.npz", seed=101)` |

Import `preview` and `run` from `gwpt_cuda`. To execute, replace `--describe` with `-o runs/new` or use `run("signal.npz", seed=101, out="runs/new")`. Use the main thread of a fresh Linux process before initializing CUDA, as CPU workers use fork. A notebook with CUDA already loaded can launch a separate CLI process. The Python result contains status, retained and seconds. Use the CLI to resume or load trusted prepared manifests.

CLI options and Python keywords override the YAML run block. The default long profile retains 10,000 sweeps. The smoke profile retains 64 for execution checks. A custom step count requires long and an even number of sweeps of at least 64. The R14 sampler starts with 8 temperatures and allows up to 12, with 32 walkers per temperature by default. The original `--config`, `--input`, `--npz` and `--out` spellings remain supported.

## Event YAML

Start from [external.yaml](../examples/external.yaml). Event fields belong to the individual observation. Every name, time and bound is explicit.

| Field | Units and conventions |
|---|---|
| name | A short label, beginning with an ASCII letter or digit. Use letters, digits, dots, hyphens or underscores. |
| detectors | A string such as H1+E2, ET, HL, LVK, or ET+LVK. Preserve channel order in all arrays. |
| geometry | triangle selects LAL catalog geometry. bilby-native selects Bilby geometry. The field applies to the full network. |
| trigger_time, start_time, duration | GPS seconds, GPS seconds, seconds. The full time prior must fit inside the segment. |
| f_min, f_max | Positive Fourier-bin edges in Hz. The minimum can be a number or a mapping with every detector ID. All detectors share the upper edge. |
| reference_frequency | 20 Hz, fixed by the source transformation. |
| chirp_mass, mass_ratio | Increasing pairs of bounds on detector-frame chirp mass in solar masses and q = m2/m1 in (0,1]. The sampler uses densities proportional to Mc and (1+q)^0.4 / q^1.2 within these independent bounds. |
| luminosity_distance | Positive bounds in Mpc enclosing 500 Mpc, the amplitude-transport reference distance. |
| distance_prior | uniform_volume (default, density proportional to squared distance), uniform, or tabulated. These are explicit choices. The demo prior has no automatic cosmology correction. |
| time_offset | Bounds on geocentric time relative to trigger_time in seconds, straddling zero. |

Choose a time window and a Fourier band that contain the modeled signal. A changed duration does not convert the short-signal approximation into a moving-detector or long-inspiral analysis. Large segments increase shared-memory and GPU FFT requirements.

### Source and waveform conventions

Use the 15 source fields in [hl.yaml](../examples/hl.yaml). All angles are radians. Spin magnitudes have support from 0 to 0.99 with isotropic tilt priors. Spins, polarization and the orientation use the 20 Hz reference. The sky prior is isotropic. Allowed physical boundary values include equal masses and zero spin in an injection. The sampler transforms bounded continuous coordinates into their open intervals. The source fields are optional for external measurements and omitted from packed files.

Set injection.waveform for generation and run.waveform or --waveform for recovery. Defaults use IMRPhenomXPHM with PhenomXPrecVersion 320, PhenomXPFinalSpinMod 2 and PhenomXHMReleaseVersion 122022. The optional Bilby injection engine uses Bilby geometry and the same XPHM options. It uses the demo PSDs when called through gwpt inject. The live interferometer adapter instead uses each object's PSD.

For IMRPhenomXAS, IMRPhenomD, IMRPhenomXHM and IMRPhenomHM the waveform takes aligned components a_i cos(tilt_i), with theta_jn as inclination. The 15-coordinate prior is retained. This induces a projected spin prior, and the two spin azimuths do not enter the waveform. Interpret recovered spin magnitudes, tilts and derived chi_p accordingly. Do not infer precession from those nuisance variables. The TaylorF2 generator accepts component masses between 1 and 3 solar masses, aligned spin magnitudes up to 0.05 and zero tidal deformabilities. TaylorF2 sampling would require a separate source prior and waveform contract.

## Existing Bilby interferometers

Install the bilby extra in the environment containing the populated interferometers. The event must match their readout order, time segment, frequency bins and priors. Use bilby-native geometry.

```python
import yaml
from gwpt_cuda.bilby_io import from_interferometers
from gwpt_cuda.observation import save

with open("my-event.yaml") as stream:
    event = yaml.safe_load(stream)["event"]
save("signal.npz", from_interferometers(ifos, event))
```

Once converted, the portable file includes the geometry. Recovery can run without Bilby. The `--truth` check requires zero noise and no calibration offsets.

## Raw NPZ schema

D is the number of readouts and F is the number of frequency bins. Use Unicode strings and finite numeric arrays with no Python objects. Use float64 times and frequencies, and complex128 strain. Files are read with allow_pickle=False.

| Field | Shape | Content |
|---|---|---|
| channels | D | Exact expanded order. ET+LVK expands to E1 E2 E3 H1 L1 V1 K1. |
| time_reference | scalar | geocent |
| trigger_time, start_time | scalars | GPS values identical to the event specification |
| frequency | F | Uniform grid k / duration from the lowest f_min to f_max inclusive |
| strain | D × F | Unwhitened complex frequency-domain strain, projected into detectors with the arrival-time phase relative to start_time already applied |
| inverse_psd or psd | D × F | Supply exactly one. The PSD is one-sided power per Hz. Use inverse_psd with zeros to mask lines and bins outside a channel's band. |
| location, response | D × 3, D × 3 × 3 | Optional pair. Earth-fixed Cartesian detector vertices in metres and dimensionless antenna tensors. Use actual injector geometry whenever possible. |
| calibration_basis | D × 10 × F | Interpolation from nodes to frequency |
| calibration_mean, calibration_sigma | D × 20 | First ten fractional amplitude nodes, then ten phase nodes in radians |
| distance_grid, distance_density | equal-length vectors | Required together only for tabulated distance. Strictly increasing grid including both endpoints, positive finite density values. |

All three calibration fields must be supplied together or omitted together. If omitted, the example uses a cubic spline in log frequency, zero means, 0.01 amplitude standard deviation and 0.01 rad phase standard deviation. Each readout contributes 20 independent standard normals z. The physical node values are mean + sigma × z. A zero width makes that node fixed while retaining its auxiliary coordinate. For real calibration uncertainty provide the experiment's own node model. Cross-channel noise correlations and correlated calibration priors are outside this likelihood.

The portable file records the ordered vertices and tensors, including a geometry fingerprint. Recovery uses the stored arrays. If raw data supply only a profile name, packing uses the local catalog, and the output states that the geometry was declared at packing. A fingerprint cannot establish the original geometry retrospectively. For data from earlier releases, supply the original tensors and check the time convention and priors.

## Waveform execution

`run.waveform` selects the recovery model. `run.waveform_backend` chooses the execution device for the two source polarizations. Both settings use the same R14 sampling schedule. The detector network, waveform parameters, calibration scheme, likelihood and convergence criteria stay fixed when changing backend.

```yaml
run:
  seed: 9131
  workers: 8
  profile: long
  waveform: IMRPhenomXPHM
  waveform_backend: split
  gpu_fraction: 0.5
```

- `cpu` uses a LALSuite process pool and sends complex128 polarizations to the GPU. This is the default. Sampling still requires CUDA.
- `cuda` generates both polarizations with native FP64 kernels. No LAL waveform worker pool is created. Data preparation, process control and some model setup still run on the host.
- `split` assigns source points to the two backends. It uses a stable hash of floor(100000 × detector-frame chirp mass in solar masses). The assignment applies to an entire waveform. The actual unrounded physical values go to the evaluator. The key is independent of batch position, detector count, temperature and fast coordinates. Replaying the same source uses the same evaluator after a swap or repacking. The fraction is a target across distinct mass keys, so observed shares vary. Repeated masses can concentrate on one backend. The default is 0.5, with strictly 0 < gpu_fraction < 1. Omit gpu_fraction for the other modes.
- The CLI equivalents are --waveform-backend and --gpu-fraction. Use --describe to inspect the recovery plan on the CPU. It checks data and supported settings. Actual CUDA compilation and optional dependency checks happen during execution.
- The portable native path expects a 20 Hz reference bin in the common frequency grid. Pv2 spin and mass conversion stays within the native 18 to 1 mass ratio limit. A wider prior should use CPU waveforms. D, HM and Pv2 require the native extra with BBHx for CUDA 12. TaylorF2 is available through [polarizations](../examples/polarizations.py). A native evaluation failure stops the run. It cannot be counted as a prior rejection.
- Use `gwpt inject --waveform-backend cuda` for a single standalone simulated data set. Keep injection.engine set to lal in that template. The CLI override is stored as cuda in the portable file's origin. The separate command creates the waveform on CUDA and applies response and noise on the CPU. A direct run with --config always uses its declared injection engine, even if recovery uses CUDA. Bilby injections retain their own waveform and geometry. The injected source parameters are excluded from the recovery input.
- For a portable restart use `gwpt run --resume --out runs/example`. The backend and fraction are recovered from PLAN.json. Changing either is rejected. For prepared events repeat the original options with --resume. Use fresh folders after upgrading. The diagnostic comparator rejects mixed backend settings.

### Equal-mass limit

For positive component masses the symmetric mass ratio eta = m1 m2 / (m1 + m2)^2 cannot exceed 1/4. Near equal masses, direct FP64 arithmetic can round it one unit in the last place above this bound. Taking sqrt(1 - 4 eta) then produces a nonfinite value. In the Pv2 Wigner rotation, eta is capped at the physical maximum after validation of the inputs.

The BBHx Pv2 carrier takes the equal-mass limit, keeping total mass fixed, if |m1 - m2| / (m1 + m2) ≤ 4 sqrt(epsilon). The input spin mapping and Euler calculation continue to use the original masses. The native D and HM adapters use the established carrier convention with 1 - 4 eta ≤ 64 epsilon, where epsilon is the double-precision machine epsilon. The CPU HM call uses the same limit because unmodified LAL HM can return nonfinite polarizations in that region. This is a numerical approximation in an extremely narrow region near q = 1. The priors, stored mass samples and sampler decisions are evaluated in their original coordinates. Agreement at this boundary for HM compares two implementations using this shared limiting convention.

## Prepared H1+L1 events

The historical prepared-event route uses trusted runtime source, L1-referenced arrival time and the existing event preparation receipt. It accepts the original set of H1 and L1 arrays and calibration information. A manifest can load Python and CUDA source, so use only trusted bundles. Ordinary portable files contain no such source.

```bash
gwpt-event --prepared EVENT_PREPARED.npz --preparation EVENT_PREPARATION.json \
  --event YOUR_EVENT_ID --out events/obs
gwpt run --manifest events/obs/EVENTS.json --seed 731 --out runs/obs --describe
```

Match the event ID and IMRPhenomXPHM-SpinTaylor model in the preparation receipt. The builder records trigger_time and time_reference in the new manifest. Use the exact same original options plus --resume to continue interrupted prepared-event runs. For other channel combinations, build a geocentric portable observation from the corresponding detector data.
