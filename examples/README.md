# Examples · 调用示例

Run from the repository root after [installation](../README.md). Pick new paths for each output. The examples generate signals locally. Previewing a plan only needs a CPU. Sampling requires a CUDA GPU even when the CPU generates waveforms.

请先按[安装说明](../README.md)安装，在仓库根目录执行命令。每次输出请使用新路径。示例在本机生成模拟信号，预览只需 CPU。即使波形由 CPU 生成，正式采样也需要 CUDA 显卡。

## Choose a network and waveform · 选择探测器与波形

[network.py](network.py) uses the source and priors in [hl.yaml](hl.yaml). The lower frequency limit is 10 Hz for each ET readout and 20 Hz elsewhere. Omit `--noise-seed` for zero noise. The sampler has a separate seed.

[network.py](network.py) 读取 [hl.yaml](hl.yaml) 的源参数和先验，将 ET 各路的频率下限设为 10 Hz，其他台站设为 20 Hz。省略 `--noise-seed` 即为零噪声注入，采样器单独设置随机种子。

```bash
python examples/network.py --detectors V1 --waveform IMRPhenomD
python examples/network.py --detectors ET --waveform IMRPhenomXHM --backend cuda
python examples/network.py --detectors H1+V1 --waveform IMRPhenomPv2
python examples/network.py --detectors ET+LVK --noise-seed 7 --save work/network.npz
```

The last command saves one observation with seven readouts. Use that file for several recoveries. Change `--seed` to repeat an analysis or `--waveform` to study waveform dependence. Remove `--describe` in the second command to start sampling.

最后一条命令保存七路观测数据。可在相同数据上改用不同的 `--seed` 做重复分析，或调整 `--waveform` 研究波形选择的影响。去掉第二条命令中的 `--describe` 即可启动该次采样。

```bash
gwpt check --input work/network.npz
gwpt run work/network.npz --seed 101 --waveform IMRPhenomXP --describe -o work/xp
```

To inject and sample in one Python process, pass `--sample`. The following command injects a precessing binary with higher modes, recovers with a different model and retains 10,000 sweeps. Omit `--recover` to use the injection model for recovery.

使用 `--sample` 可在一个 Python 进程中完成注入和采样。下例注入含进动与高阶模的双黑洞信号，以另一种模型反推参数，保留 10,000 轮。省略 `--recover` 时，注入和推断使用同一模型。

```bash
python examples/network.py --detectors HL --waveform IMRPhenomXPHM \
    --recover IMRPhenomXP --noise-seed 17 --seed 42 --sample work/hl-xp
```

## Editable configurations · 可编辑的配置文件

| YAML | Signal · 信号 | Recovery waveform backend · 推断阶段波形计算 |
|---|---|---|
| [hl.yaml](hl.yaml) | H1 + L1 | CPU |
| [hl_cuda.yaml](hl_cuda.yaml) | H1 + L1, zero noise · 零噪声 | CUDA |
| [single.yaml](single.yaml) | V1 | CPU |
| [et.yaml](et.yaml) | E1 + E2 + E3 | CPU |
| [bilby.yaml](bilby.yaml) | ET + LVK, Bilby geometry · Bilby 几何 | CPU |

```bash
gwpt list
gwpt run examples/et.yaml --describe
gwpt run examples/hl_cuda.yaml --waveform-backend split --gpu-fraction 0.5 --describe
```

For a matched comparison between CPU and CUDA waveforms, use the **same** input and change only `--waveform-backend`. The two HL templates use different noise settings.

比较 CPU 和 CUDA 的波形实现时，请使用**同一份输入**，只切换 `--waveform-backend`。两个 HL 模板采用的噪声设置不同。

## Standalone polarizations · 单独生成波形极化分量

[polarizations.py](polarizations.py) computes the two frequency-domain polarizations. TaylorF2 is available at this level only. The BBH sampler uses the seven IMRPhenom models listed by `gwpt list`.

[polarizations.py](polarizations.py) 计算频域的两个极化分量。TaylorF2 仅用于此类波形生成。双黑洞参数估计支持 `gwpt list` 所列的七种 IMRPhenom 模型。

```bash
python examples/polarizations.py --waveform TaylorF2 --backend cpu
```

## Bring your own data · 接入已有数据

**Bilby.** Install the `bilby` extra. [from_bilby.py](from_bilby.py) builds an example network. Replace `simulate_ifos(...)` with your populated interferometers and supply a matching event definition. The optional truth check below is specific to the zero-noise example.

**Bilby。** 安装 `bilby` 可选依赖。[from_bilby.py](from_bilby.py) 演示如何从干涉仪对象读入数据。已有数据时，将 `simulate_ifos(...)` 替换为自己的干涉仪列表，同时提供对应的事件配置。下方真值核对命令仅适用于此处的零噪声示例。

```bash
python examples/from_bilby.py --out work/bilby.npz
gwpt check --input work/bilby.npz --truth examples/bilby.yaml
```

**Frequency-domain strain.** [projected_data.py](projected_data.py) illustrates the raw arrays for two detectors. Keep detector order, frequency grid, times and geometry consistent with [external.yaml](external.yaml). Use the observation's own PSD and calibration model for measured data.

**频域应变。** [projected_data.py](projected_data.py) 演示双台站数据的数组格式。台站顺序、频率网格、时间和几何须与 [external.yaml](external.yaml) 一致。分析实测数据时，应使用相应的噪声功率谱和定标模型。

```bash
python examples/projected_data.py --out work/raw.npz
gwpt pack --config examples/external.yaml --input work/raw.npz -o work/ready.npz
gwpt run work/ready.npz --seed 43 --describe
```

## Read a completed run · 读取采样结果

```bash
python examples/posterior.py work/hl-xp --corner work/hl-xp.pdf
```

[posterior.py](posterior.py) checks the saved file digests and prints the 5th, 50th and 95th percentiles of six marginals. Plot titles use the median and the 16th and 84th percentiles. The command reports local diagnostics. Use independently initialized runs to assess reproducibility. For aligned-spin waveforms, the derived spin-precession parameter is a nuisance quantity.

[posterior.py](posterior.py) 核对文件摘要，输出六个边缘分布的第 5、50 和 95 百分位数。图中标题采用中位数及第 16 和 84 百分位数。命令显示单次运行的局部诊断，重复性需要使用独立初态评估。对于自旋对齐模型，派生的进动自旋量不具有进动测量的含义。
