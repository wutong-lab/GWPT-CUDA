# GWPT-CUDA

[![arXiv:2612.47196](https://img.shields.io/badge/arXiv-2612.47196-B31B1B.svg)](https://arxiv.org/abs/2612.47196)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](#安装)
[![CUDA 12](https://img.shields.io/badge/CUDA-12-568500.svg)](#安装)
[![License: GPL-2.0-or-later](https://img.shields.io/badge/License-GPL--2.0--or--later-555555.svg)](LICENSE)

**用单张 NVIDIA 显卡对双黑洞并合信号进行贝叶斯参数估计。**

GWPT-CUDA 是一个用于引力波参数估计的 Python 库。它采用并行回火马尔可夫链蒙特卡洛采样，将不同温度层的候选点合为一批。原生 CUDA 核函数在完整的分析频率网格上计算探测器响应，并以双精度计算探测器网络似然。波形可由多核 CPU、GPU 或两者协同生成。

[English](README.md) · [安装](#安装) · [中文教程](docs/tutorial.zh-CN.md) · [调用示例](examples/README.md) · [输入格式](docs/data.md) · [H1+L1 专用格式](docs/hl.md) · [论文引用](#论文引用)

## 相关论文

**[Rapid Gravitational-Wave Inference with Batched Parallel Tempering](https://arxiv.org/abs/2612.47196)**<br>
Hengyu Wu, Tonghua Liu, Cheng-Gang Shao, Shuo Cao, Bing Sun, Marek Biesiada, and Kai Liao (2026).

[arXiv:2612.47196](https://arxiv.org/abs/2612.47196) · [PDF](https://arxiv.org/pdf/2612.47196) · [BibTeX](CITATION.bib) · [DOI](https://doi.org/10.48550/arXiv.2612.47196)

我们用多核 CPU 和一张 GeForce RTX 4070 SUPER 重新分析了 GWTC-5.0 中的五个双黑洞并合事件。每个事件的 55 维联合推断耗时 **20.5–23.8 分钟**，包括初态搜索、预热和 10,000 次生产迭代。

<p align="center">
  <a href="https://arxiv.org/pdf/2612.47196#page=2">
    <img src="docs/figures/framework.svg" width="560" alt="八个温度层的候选点合为一批，CPU 并行生成波形，GPU 计算似然，各层更新状态并尝试交换，冷层输出后验样本。">
  </a>
</p>

**图 1**　每个半步，8 个温度层各有 16 个行者提出新状态。当全部 128 个候选点都需要新波形时，CPU 并行生成波形，GPU 通过一次调用计算整批候选点的探测器网络似然。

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
