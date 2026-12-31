# GWPT-CUDA

在单张 NVIDIA 显卡上对双黑洞引力波信号做贝叶斯参数估计。程序采用并行回火马尔可夫链蒙特卡洛采样，在原始分析频率网格上用原生 CUDA 完成探测器投影和双精度似然计算。波形可由多核 CPU、GPU 或两者协同生成。

[English](README.md) · [中文教程](docs/tutorial.zh-CN.md) · [调用示例](examples/README.md) · [输入格式](docs/data.md) · [H1+L1 专用格式](docs/hl.md) · [arXiv:2612.47196](https://arxiv.org/abs/2612.47196) · [论文引用](#论文引用)

## 安装

建议使用 Linux 和 Python 3.11。正式采样需要兼容的 NVIDIA 驱动以及包含 NVRTC 和 cuFFT 的 CUDA 12 环境。在源码根目录执行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install '.[cuda]'
gwpt list
```

| 安装命令 | 适用场景 |
|---|---|
| `python -m pip install .` | CPU 波形、模拟注入、数据制备、预览和读取后验 |
| `python -m pip install '.[cuda]'` | 七种双黑洞模型均可通过 CPU 生成波形并用 CUDA 采样。也支持原生 GPU 生成 XPHM、XP、XHM、XAS 和 TaylorF2 波形 |
| `python -m pip install '.[native,bilby]'` | 包含 CUDA 支持，另装 BBHx 以生成 D、HM、Pv2 的 GPU 波形，并接入 Bilby |

## 第一次运行

先生成可编辑的配置文件，再模拟一份观测并检查采样计划。这三步只需 CPU。

```bash
gwpt init event.yaml --detectors HL --waveform IMRPhenomXPHM
gwpt inject --config event.yaml -o work/signal.npz
gwpt run work/signal.npz --seed 42 --describe
```

在 GPU 上开始正式采样，完成后读取后验并绘制 corner 图。

```bash
gwpt run work/signal.npz --seed 42 -o runs/hl
python examples/posterior.py runs/hl --corner work/hl.pdf
```

YAML 同时描述模拟信号和采样设置。NPZ 只保存观测及其元数据。从 NPZ 开始分析时，如果想用其他波形代替默认的 IMRPhenomXPHM，请显式加上 `--waveform`。

## 在 Python 中调用

下例联合使用 ET 与 LVK 的七路数据。噪声种子控制模拟观测，采样种子控制独立初态和后续演化。

```python
from gwpt_cuda import inject, preview, run

data = inject("work/joint.npz", detectors="ET+LVK", waveform="IMRPhenomXHM",
              source={"chirp_mass": 31.0, "mass_ratio": 0.8}, noise_seed=7)
options = dict(seed=101, waveform="IMRPhenomXHM", waveform_backend="cpu")
print(preview(data, **options)["config"])
result = run(data, out="runs/joint", **options)
print(result["status"], result["retained"])
```

请在尚未初始化 CUDA 的新 Python 进程中采样，以便先建立 CPU 波形进程池。只想预览时执行到 `preview` 即可。

## 波形和探测器

| 模型类型 | 可选波形 |
|---|---|
| 进动与高阶模 | IMRPhenomXPHM |
| 进动 | IMRPhenomXP、IMRPhenomPv2 |
| 自旋对齐与高阶模 | IMRPhenomXHM、IMRPhenomHM |
| 自旋对齐 | IMRPhenomXAS、IMRPhenomD |
| 仅生成旋近波形的两个极化分量 | [TaylorF2](examples/polarizations.py)，低自旋、零潮汐形变 |

**H1、L1、V1、K1、E1、E2、E3** 可以单独使用，也可以按指定顺序组合。`LVK` 展开为 H1+L1+V1+K1，`ET` 展开为三角形的三路读出。每一路在 15 个源参数基础上增加 20 个定标参数。[多探测器示例](examples/network.py) 演示单台站、多台站以及用不同模型注入和反推。

## 采样与诊断

默认采用 r29 论文分析所用的 R14 采样结构。预热从 8 层温度开始，自适应增加到最多 12 层，每层 32 个 walker。预热后默认保留 10,000 轮冷层样本，可用 `--steps` 调整。[中文教程](docs/tutorial.zh-CN.md) 介绍各网络的天空位置提议、断点续跑、独立链对照和诊断解释。

已有观测可从 [Bilby 干涉仪对象](examples/from_bilby.py) 或[制备好的频域应变](examples/projected_data.py) 接入。使用 L1 到达时刻的 H1+L1 数据请使用[专用接口](docs/hl.md)。

## 论文引用

如果你在研究中使用 GWPT-CUDA，请引用我们的论文 [Rapid Gravitational-Wave Inference with Batched Parallel Tempering](https://arxiv.org/abs/2612.47196)，并注明所用波形模型和观测数据的来源。

[获取 BibTeX](CITATION.bib) · [DOI 10.48550/arXiv.2612.47196](https://doi.org/10.48550/arXiv.2612.47196)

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

[许可证](LICENSE) · [代码来源](NOTICE) · [引用元数据](CITATION.cff)
