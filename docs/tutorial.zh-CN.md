# 从模拟信号到后验分布

[安装](../README.zh-CN.md) · [English](tutorial.md) · [完整示例](../examples/README.md) · [频域数据格式](data.md)

以下命令从源码根目录执行。每个输出文件和采样目录都使用新路径。配置、模拟观测和一次采样各有独立用途。建议先保存一份观测，再用它比较不同波形或初态。

## 1. 选择探测器和波形

用 `gwpt list` 查看全部模型和通道。下面三条命令分别创建单台站、ET 三角形和联合观测的配置。可任选其中一份编辑。

```bash
gwpt init v1.yaml --detectors V1 --waveform IMRPhenomD
gwpt init et.yaml --detectors ET --waveform IMRPhenomXHM
gwpt init joint.yaml --detectors ET+LVK --waveform IMRPhenomXPHM
```

| 名称 | 展开后的读出顺序 | 参数维数 |
|---|---|---|
| H1、L1、V1、K1、E1、E2 或 E3 中的任意一个 | 单路 | 35 |
| HL | H1、L1 | 55 |
| HLV | H1、L1、V1 | 75 |
| LVK 或 HLVK | H1、L1、V1、K1 | 95 |
| ET | E1、E2、E3 | 75 |
| H1+E2 | H1、E2 | 55 |
| ET+LVK | E1、E2、E3、H1、L1、V1、K1 | 155 |

可用加号或逗号组合任意不重复的通道。程序保留输入顺序。每路包含 10 个幅度和 10 个相位定标系数。ET 的三路共用一个三角形布局。当前似然假设各通道噪声相互独立。

`gwpt init --waveform` 同时设置注入模型和反推模型。可在配置中分别调整以下内容。

| 配置项 | 含义 |
|---|---|
| `event` | 通道、几何、GPS 时刻、分析频段、时长与先验边界 |
| `source` | 模拟信号的 15 个源参数。质量以探测器参考系太阳质量表示，距离为 Mpc，角度为弧度 |
| `injection.waveform` 和 `injection.noise_seed` | 注入波形和噪声。将后者设为 `null` 可生成零噪声信号 |
| `run.waveform` 和 `run.waveform_backend` | 采样使用的波形与计算后端 |
| `run.seed`、`run.steps` 和 `run.workers` | 采样种子、预热后保留的轮数和 CPU 波形进程数 |

网络模板默认使用 ET 10 Hz、其他台站 20 Hz 的低频截止值，参考频率为 20 Hz。示例采用短时双黑洞信号和设计噪声曲线。实测数据应采用自己的功率谱、频率掩码和定标模型。延长分析片段时，还要检查静态探测器近似和显存需求。

## 2. 保存并检查一次注入

```bash
gwpt inject --config joint.yaml -o work/joint.npz
gwpt check --input work/joint.npz
gwpt run work/joint.npz --seed 101 --waveform IMRPhenomXPHM --describe
```

核对 `config.detectors` 的通道顺序、`config.dimension` 的 155 维以及 `plan.retained` 的 10,000 轮。预览只核对输入和计划，实际编译 CUDA 核函数发生在采样启动时。

如需对零噪声注入检查残差，先在 YAML 中写入 `noise_seed: null`，用新路径重新生成观测，再执行 `gwpt check --input work/zero.npz --truth joint.yaml`。带噪声的观测不能按这一零残差标准判断。

## 3. 运行和续跑

```bash
gwpt run work/joint.npz --seed 101 --waveform IMRPhenomXPHM -o runs/joint-101
```

如需切换波形后端，选用下表的选项。三种模式都在 GPU 上计算似然。

| 参数 | 波形计算 |
|---|---|
| `--waveform-backend cpu --workers 8` | 使用 8 个 LALSimulation 工作进程。通用接口默认 4 个 |
| `--waveform-backend cuda` | 用原生 CUDA 核函数计算两个极化分量 |
| `--waveform-backend split --gpu-fraction 0.5` | 根据源参数稳定分配波形任务，实际比例随输入变化 |

原生波形要求频率网格含 20 Hz。Pv2 的原生后端要求质量比下限至少为 1/18。D、HM 和 Pv2 的 GPU 波形还需 `native` 可选依赖。使用 `--steps 5000` 可缩短保留阶段，合法轮数为不小于 64 的偶数。`--walkers` 可选 32 或 64，`--candidates` 可选 512 或 1024。

按一次 Ctrl+C 后等待检查点写完。仅对中断且存在有效检查点的通用任务执行下一条命令。

```bash
gwpt run --resume -o runs/joint-101
```

保持软件、输入和预算不变。若要改模型或轮数，请另建输出目录。对只需一次采样的模拟信号，也可直接执行 `gwpt run et.yaml -o runs/et`。它会使用 YAML 中的注入和采样设置。

## 4. 在 Python 中控制网络

下例在 H1、V1 和 ET 三个读出上注入同一个信号。保留观测文件后，分别预览两种反推模型。

```python
from gwpt_cuda import inject, preview, run

path = inject("work/mixed.npz", detectors="H1+V1+ET",
              waveform="IMRPhenomXPHM", noise_seed=123,
              source={"luminosity_distance": 900.0, "mass_ratio": 0.7})
for model in ("IMRPhenomXPHM", "IMRPhenomXP"):
    info = preview(path, waveform=model, seed=2026)
    print(info["config"]["waveform"], info["config"]["dimension"])

# 在新进程内、初始化 CUDA 之前调用
# report = run(path, out="runs/mixed-xp", waveform="IMRPhenomXP", seed=2026)
```

Python 的 `inject` 在省略 `noise_seed` 时使用零噪声。选择 `engine="cuda"` 时应在独立进程中生成注入，再从新进程加载 NPZ。只需波形时运行 `python examples/polarizations.py --waveform TaylorF2`。TaylorF2 的独立接口使用 1–3 太阳质量的分量质量、绝对值不超过 0.05 的轴向自旋和零潮汐形变。当前采样器使用双黑洞先验。

## 5. 使用自己的数据

- **Bilby**。参考 [from_bilby.py](../examples/from_bilby.py)，将已经填充的干涉仪对象和匹配的 `event` 传给 `from_interferometers`。选用 `bilby-native` 几何。导入时保存读出顺序、位置、响应张量、功率谱与频率掩码。
- **其他软件产生的频域数据**。参考 [projected_data.py](../examples/projected_data.py) 和 [external.yaml](../examples/external.yaml)。传入已投影、未白化的复数应变及单边 PSD 或逆 PSD。使用逆 PSD 的零值屏蔽频点。可同时传入自己的定标基、均值和标准差。
- **已制备的 H1+L1 事件**。使用 [gwpt-hl](hl.md) 和 L1 到达时刻。通用 NPZ 使用地心到达时刻。转换时需计入相应天空方向的传播时延。

```bash
python examples/projected_data.py --out work/raw.npz
gwpt pack --config examples/external.yaml --input work/raw.npz -o work/ready.npz
gwpt run work/ready.npz --seed 222 --describe
```

## 6. 后验与独立链

```bash
python examples/posterior.py runs/joint-101 --corner work/joint.pdf
```

`REPORT.json` 记录状态和耗时，`GATE.json` 记录局部诊断。`DRAWS.npz` 中的 `physical` 依次按轮次、冷层集合、walker 和参数排列。通用接口的列名见 `SCHEMA.json`。若固定预算跑满，默认得到 10,000 × 32 行有相关性的冷层样本。需要用有效样本量评估精度。

`NOT_READY` 表示预热未达到生产条件。`LOCAL_FAIL` 表示局部诊断有未通过项。`LOCAL_PASS` 表示该次运行通过局部诊断。要评估不同初态下的重复性，可在已完成的 101 号任务之外，再串行补跑三条独立链。

```bash
for seed in 102 103 104; do
  gwpt run work/joint.npz --seed "$seed" --waveform IMRPhenomXPHM -o "runs/joint-$seed"
done
gwpt compare runs/joint-101 runs/joint-102 runs/joint-103 runs/joint-104
```

比较器要求四次完整、未中断的运行使用同一观测、模型、后端、软件和采样计划。它用每轮冷层均值估计跨初态的秩归一化 R̂ 和有效样本量。自旋对齐模型中的方位角是辅助坐标，不能将其解释为进动测量。

## 7. 采样结构

通用接口与已制备事件共用 R14 采样流程。四组初始搜索为单条并行回火温度梯子提供起点。预热阶段调整温度和提议分布，进入生产后冻结。默认 8 层、每层 32 个 walker，必要时增加到最多 12 层。单台站使用当地天顶轴构造天空位置提议，多台站使用最长基线，单独使用三路 ET 三角形时采用专用的旋转与镜像提议。接受概率始终使用所有选中通道的似然。
