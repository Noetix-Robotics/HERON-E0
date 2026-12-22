# Heron-E0

[English](README.md) · 简体中文

Heron-E0 根据一张第一视角 RGB 图像、一条文字指令和机器人当前的状态，预测接下来一段时间的全身与双手动作。模型使用冻结的 Qwen3-VL-4B 编码图像和指令，再由一个采用流匹配训练的 16 层 Transformer 生成动作序列。

每帧动作包含 64 维 SONIC 全身运动编码，以及左右手各 7 个关节的目标位置。两个接口的动作序列均按 50 Hz 采样，每帧对应 20 毫秒的运动。

| 接口 | RGB 输入 | 状态维度 | 每次请求的输出 | 欧拉积分步数 | 通信方式 |
| --- | --- | --- | --- | --- | --- |
| [HUMANO](docs/humano.md) | 640 × 360 | 46 | 40 × 78 | 4 | HTTP，端口 22085 |
| [宇树 G1 搭配 Dex3 灵巧手](docs/g1.md) | 256 × 256 | 43 | 32 × 78 | 8 | ZeroMQ，端口 22100 |

HUMANO 的状态向量包含额外的 3 维重力投影。G1 服务每次向前推进 26 帧，将上一次预测的最后 6 帧作为下一段动作的开头。

## 查看实验配置

请在仓库根目录运行本文中的命令。下面两条命令只用到 Python 标准库和仓库内的文件，分别打印 Basic 训练配置和 Joint 评测计划。运行时无需加载权重、读取演示数据或启动仿真器。

```bash
python3 humano/launch.py basic --data data/train --dry-run
python3 humano/evaluate.py --protocol joint --out outputs/eval --plan
```

## 安装

参考训练环境使用 Linux、Python 3.10 和支持 BF16 的 CUDA 显卡。在虚拟环境中安装模型代码、G1 训练程序和策略服务。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e .
```

训练 HUMANO 策略时，请保留完整源码目录，并安装以下依赖。编译 FlashAttention 2 需要与 PyTorch 构建版本匹配的 CUDA 工具包。G1 训练程序和两个策略服务也支持通过 `--attention sdpa` 使用 PyTorch 自带的 SDPA。

```bash
python -m pip install -r humano/requirements.txt
MAX_JOBS=4 python -m pip install flash-attn==2.8.3.post1 --no-build-isolation
```

## 模型权重

| 权重包 | 大小 | 下载地址 |
| --- | --- | --- |
| Heron-E0 基础模型 | 约 8.9 GiB | |

源码包不含模型权重和数据集。请将基础模型完整解压到 `checkpoints/base/`，确保该目录下直接包含 `architecture.json`、`action.safetensors` 和 `vlm/` 目录。加载器只读取本地文件。

```bash
python scripts/check_base.py
```

校验脚本会逐项比对[文件校验值](docs/base.sha256)，并按两种接口的参数布局加载动作头。基础模型用于初始化训练。启动策略服务还需要微调后的动作头及其配套的状态和动作归一化统计量。文件结构见[模型说明](docs/model.md)。

## HUMANO

将 [HUMANO](https://modelscope.cn/datasets/SymbiosisRobotics/HUMANO) 的 5,000 条分布内演示轨迹放在 `data/train/` 下，保留全部 8 个任务组的目录结构。每次训练请使用新的输出目录。

### 检查训练流程

第一条命令校验 Basic 数据。接下来在单张显卡上执行两次参数更新，再导出动作头。正式评测程序会排除这次试跑生成的检查点。

```bash
python humano/launch.py basic --data data/train --check
python humano/launch.py basic --data data/train --smoke --output outputs/diagnostic
python humano/export.py basic --run outputs/diagnostic --smoke --output outputs/diagnostic.safetensors
```

### 训练并启动 Basic 策略服务

完整的 Basic 训练使用 8 张显卡，共运行 20,000 步。最后一条命令会在当前终端持续运行 HTTP 服务。

```bash
python humano/launch.py basic --data data/train --output outputs/basic
python humano/export.py basic --run outputs/basic --output outputs/policies/basic.safetensors
heron-humano --checkpoint outputs/policies/basic.safetensors --attention sdpa
```

另开一个终端，激活同一虚拟环境，运行 `python scripts/test_humano.py`，即可用合成观测测试服务。正式评测还需要单独准备 HUMANO 仿真器、SONIC 解码器和评测资源。

[实验复现指南](docs/humano.md)介绍了数据准备、8 个任务组的独立训练（Per-Suite）、联合训练（Joint）以及 8 种条件下的评测方法。每份[训练配置](humano/configs/)分别指定训练总步数和导出检查点的步数。即使选用较早的检查点，也要保留原定训练总步数，因为学习率调度依赖这个数值。

## 宇树 G1 与 Dex3 灵巧手

下面的示例生成一对合成的 MP4 和 NPZ 文件，训练两步后启动 ZeroMQ 服务。请确保 `data/example` 和 `outputs/example` 两个目录尚不存在。

```bash
python scripts/example_g1.py data/example
heron-train --profile g1 --data data/example --output outputs/example \
  --steps 2 --warmup 1 --batch-size 2 --repeats 2 --workers 0 --attention sdpa
heron-g1 --checkpoint outputs/example/step-000002.safetensors --attention sdpa
```

另开一个终端，激活同一虚拟环境，运行 `python scripts/test_g1.py`。客户端会检查相邻两次预测的 6 帧重叠部分是否一致，并在本地编码 SONIC 数据包。

**请勿使用示例生成的权重控制真机。** 目前仅使用合成演示数据和本地请求测试过这套接口，尚未在实体机器人上验证，也未确认与原始 G1 训练结果一致。数据格式、会话重置方法和外部控制器要求见 [G1 接入指南](docs/g1.md)。

## CPU 测试

安装通用依赖后，在源码根目录运行以下命令。29 项测试使用 CPU 张量和包内元数据，无需模型权重、演示数据或仿真器。

```bash
python -m pip install pytest omegaconf==2.3.1
python -m pytest -q tests
```

[接口测试](tests/test_contracts.py)覆盖状态排列顺序、动作窗口、数据包格式和会话连续性。[复现测试](tests/test_reproduction.py)检查 9 套训练配置、数据采样、评测计分、异常梯度处理、损失日志、动作布局和检查点兼容性。若要在 GPU 上运行两步训练并与参考结果对比，请参阅[验证范围](docs/humano.md#verification-scope)。

## 源码目录

| 路径 | 内容 |
| --- | --- |
| [`src/heron_e0/`](src/heron_e0/) | 模型加载与推理、G1 训练、策略服务和客户端 |
| [`humano/data_specs/`](humano/data_specs/) | 轨迹元数据、数据增强规则和归一化统计量 |
| [`scripts/`](scripts/) | 权重校验、合成数据生成和服务测试 |

### HUMANO 训练模块

[`humano/launch.py`](humano/launch.py) 根据实验配置选择数据加载器并启动 [`finetune.py`](humano/engine/finetune.py)。下表中的路径均相对于 [`humano/engine/`](humano/engine/)。

| 模块 | 用途 |
| --- | --- |
| [`finetune.py`](humano/engine/finetune.py) | HUMANO 微调入口及身体、手部损失计算 |
| [`raw/dataset.py`](humano/engine/raw/dataset.py) · [`masked/dataset.py`](humano/engine/masked/dataset.py) · [`action_window.py`](humano/engine/action_window.py) | 原始和掩码观测，以及对应的 40 步动作窗口 |
| [`training_recipe.py`](humano/engine/training_recipe.py) · [`e0core/data/data_sampling.py`](humano/engine/e0core/data/data_sampling.py) · [`e0core/data/batching.py`](humano/engine/e0core/data/batching.py) | 数据增强、轨迹采样和批次组装 |
| [`model_init.py`](humano/engine/model_init.py) · [`e0core/models/policy.py`](humano/engine/e0core/models/policy.py) · [`e0core/online/observation_history.py`](humano/engine/e0core/online/observation_history.py) | 权重初始化、训练策略模型和历史状态 |
| [`e0core/schema/action_layout.py`](humano/engine/e0core/schema/action_layout.py) | 动作通道定义及旧格式转换 |
| [`e0core/training/trainer.py`](humano/engine/e0core/training/trainer.py) · [`e0core/training/optimizer.py`](humano/engine/e0core/training/optimizer.py) · [`e0core/training/checkpointing.py`](humano/engine/e0core/training/checkpointing.py) | 训练循环、学习率调度和检查点读写 |

训练使用的策略类为 `HeronE0Policy`。HUMANO 检查点保留 `student` 字段和 `e0core.action_expert.` 参数前缀，现有导出工具可以继续读取。

实验指纹的计算包含 `vision.py` 源码。由于 [`masked/vision.py`](humano/engine/masked/vision.py) 的导入路径已更新，使用掩码的实验会产生新的 `manifest_sha256`，增强规则和采样种子保持不变。

## 许可证

Heron-E0 原创代码采用 [MIT 许可证](LICENSE)。发行包还包含按 [Apache License 2.0](licenses/Apache-2.0.txt) 授权的代码，[软件包元数据](pyproject.toml)中的 SPDX 许可证表达式为 `MIT AND Apache-2.0`。各组件的来源、版权声明和适用条款见 [NOTICE.md](NOTICE.md)。
