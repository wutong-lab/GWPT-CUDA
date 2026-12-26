# Input and output conventions · 输入与输出约定

The prepared-event interface accepts conditioned frequency-domain observations for Hanford (H1) and Livingston (L1), in that order. A raw strain time series or a posterior catalog cannot be passed directly to `prepare`.

本接口接受已完成预处理的 H1、L1 双台站频域观测，台站顺序固定。原始时域应变需要先做数据制备，星表后验文件不能直接用作观测输入。

## Prepare an observation · 准备观测

```python
from gwpt import prepare, run

event = prepare("input/strain.npz", "input/event.json", "work/observation")
command = run(event, "work/analysis", seed=43, dry_run=True)
print(command)
```

For a working file-format example, generate a fresh signal first. This also works without a GPU.

下面用本地新生成的模拟信号演示完整文件格式。可在 CPU 上执行。

```bash
gwpt-hl inject --out work/template
gwpt-hl prepare --prepared work/template/inputs/EVENT_PREPARED.npz \
    --preparation work/template/results/EVENT_PREPARATION.json \
    --out work/repacked
gwpt-hl run work/repacked --out work/recovery2 --seed 43 --dry-run
```

## NPZ arrays · 频域与探测器数据

Use numeric arrays saved without pickle. F is the number of positive-frequency bins, D the size of the distance grid. Store real arrays in float64 and strain in complex128. Only the calibration names are strings.

使用无 pickle 的 NumPy 数据。F 为频点数，D 为距离网格点数。实数用 float64，应变用 complex128，定标节点名称为字符串。

| Key | Shape | Meaning / 含义 |
|---|---|---|
| frequency | (F,) | Increasing frequencies in Hz, spacing 1/duration · 频率 |
| strain | (2, F) | Complex Fourier strain relative to segment start · 复数频域应变 |
| psd | (2, F) | Positive one-sided power spectral density in 1/Hz · 单边功率谱密度 |
| mask | (2, F) | 1 for included bins, 0 for excluded bins · 有效频点 |
| response | (2, 3, 3) | Detector response tensors · 探测器响应张量 |
| location | (2, 3) | Earth-fixed detector locations in metres · 地固坐标 |
| calibration_basis | (2, 10, F) | Calibration spline basis · 定标样条基 |
| calibration_mean, calibration_sigma | (40,) each | Gaussian node means and standard deviations · 定标节点均值和标准差 |
| calibration_names | (40,) | Node labels in parameter order · 节点名称 |
| distance_grid, distance_density | (D,) each | Increasing Mpc grid and prior density per Mpc · 距离和先验密度 |
| trigger_time, start_time | scalar | GPS seconds · 触发和数据起始时刻 |
| gmst_trigger | scalar | Greenwich mean sidereal time at trigger in radians · 触发时格林尼治平恒星时 |

Order the 40 calibration coefficients by H1 then L1. Each block contains ten fractional amplitude nodes followed by ten phase nodes in radians. The inference coordinates are standardized. Apply the supplied mean and standard deviation to convert them to physical coefficients.

定标系数依次为 H1 振幅 10 项、H1 相位 10 项、L1 振幅 10 项和 L1 相位 10 项。输出为标准化坐标，物理系数等于均值加标准差乘以输出坐标。

## JSON and column order · 元数据与参数顺序

Use `event` for a new event identifier, `model` = `IMRPhenomXPHM-SpinTaylor`, `detectors` = `["H1", "L1"]`, `time_reference` = `L1`, and `reference_frequency` = 20 Hz. Supply `duration`, `waveform_minimum_frequency`, `trigger_time`, `source_bounds` (15 pairs), `safe_physical_point` (15 interior values) and `mass_ratio_normalizer`. The last quantity is the integral of (1 + q)^0.4 q^(-1.2) over the allowed mass ratios. If present, `prepared_input_sha256` must equal the SHA-256 of the actual NPZ file.

使用上表对应的元数据。触发时刻与 NPZ 保持一致，参考频率固定为 20 Hz。源参数边界有 15 对，安全点为各边界内部的 15 个值。质量比归一化常数是相应先验在质量比区间内的积分。请根据实际数据重新制备元数据、定标基与先验，不能直接将示例数值套用到观测数据。

| Index | Parameter | Unit |
|---|---|---|
| 0, 1 | chirp_mass, mass_ratio | detector-frame solar masses, dimensionless |
| 2, 3 | a_1, a_2 | dimensionless |
| 4, 5, 6, 7 | tilt_1, tilt_2, phi_12, phi_jl | radians |
| 8, 9 | theta_jn, phase | radians |
| 10 | luminosity_distance | Mpc |
| 11 | l1_time_offset | seconds relative to trigger at L1 |
| 12, 13, 14 | ra, dec, psi | radians |
| 15–54 | calibration | standardized coefficients |

The spin magnitudes range from 0 to 0.99 and tilts span 0 to π. The distance prior must contain 500 Mpc in its interior. The L1 time-offset interval must straddle zero. A geocenter arrival time requires the sky-dependent delay to L1. The example function [inject](../src/gwpt/injection.py) defines the remaining angular ranges and shows how to construct all arrays.

自旋大小范围为 0 到 0.99，倾角范围为 0 到 π。距离先验内部须包含 500 Mpc，L1 时间偏移区间须跨过零。若输入给出地心到达时间，先按天区位置和探测器几何换算为 L1 到达时间。完整示例见 [inject](../src/gwpt/injection.py)。
