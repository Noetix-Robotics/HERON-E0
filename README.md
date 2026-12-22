# Heron-E0

English · [简体中文](README_zh-CN.md)

Heron-E0 predicts a short sequence of whole-body and hand movements from one first-person RGB image, a text instruction and the robot's current state. A frozen Qwen3-VL-4B encoder processes the image and instruction. A 16-layer transformer trained with flow matching generates the actions.

Each action has 64 SONIC motion channels and seven joint targets per hand. Each frame represents 20 ms of motion (50 Hz).

| Interface | RGB input | State | Output per request | Euler steps | Transport |
| --- | --- | --- | --- | --- | --- |
| [HUMANO](docs/humano.md) | 640 × 360 | 46 values | 40 × 78 | 4 | HTTP, port 22085 |
| [Unitree G1 with Dex3](docs/g1.md) | 256 × 256 | 43 values | 32 × 78 | 8 | ZeroMQ, port 22100 |

HUMANO includes three projected gravity values in the state. The G1 service advances 26 frames per request and carries the last six predictions into the next sequence.

## Inspect the experiments

Run commands from the repository root. These two commands use only the Python standard library and the files in this checkout. They print the Basic training configuration and the Joint evaluation plan without loading weights, reading demonstrations or starting the simulator.

```bash
python3 humano/launch.py basic --data data/train --dry-run
python3 humano/evaluate.py --protocol joint --out outputs/eval --plan
```

## Installation

The reference training environment uses Linux, Python 3.10 and a CUDA GPU with BF16 support. Install the shared model code, G1 trainer and policy servers in a virtual environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e .
```

For HUMANO training, use the full source tree and install the additional dependencies below. Building FlashAttention 2 requires a CUDA toolkit that matches the PyTorch build. The G1 trainer and both servers also support PyTorch SDPA via `--attention sdpa`.

```bash
python -m pip install -r humano/requirements.txt
MAX_JOBS=4 python -m pip install flash-attn==2.8.3.post1 --no-build-isolation
```

## Model weights

| Checkpoint | Size | Download |
| --- | --- | --- |
| Heron-E0 base | ~8.9 GiB | |

The source archive excludes weights and datasets. Place the complete base bundle in `checkpoints/base/`, with `architecture.json`, `action.safetensors` and the `vlm/` directory at that level. The loader reads local files only.

```bash
python scripts/check_base.py
```

The check compares the files with [the published checksums](docs/base.sha256) and loads the action head for both interfaces. Training starts from this base. To serve a policy, you also need a fine-tuned action head with its state and action normalization statistics. See the [model layout](docs/model.md).

## HUMANO

Place the 5,000 in-distribution demonstrations from [HUMANO](https://modelscope.cn/datasets/SymbiosisRobotics/HUMANO) under `data/train/`, keeping the eight suite directories intact. Use a new output directory for each run.

### Check the training pipeline

Verify the Basic data, run two optimizer steps on one GPU and export the resulting head. The evaluation driver excludes this diagnostic checkpoint.

```bash
python humano/launch.py basic --data data/train --check
python humano/launch.py basic --data data/train --smoke --output outputs/diagnostic
python humano/export.py basic --run outputs/diagnostic --smoke --output outputs/diagnostic.safetensors
```

### Train and serve Basic

The full Basic run uses eight GPUs for 20,000 steps. The last command starts the HTTP server and keeps the terminal occupied.

```bash
python humano/launch.py basic --data data/train --output outputs/basic
python humano/export.py basic --run outputs/basic --output outputs/policies/basic.safetensors
heron-humano --checkpoint outputs/policies/basic.safetensors --attention sdpa
```

In a second terminal, activate the same environment and run `python scripts/test_humano.py`. This checks the service with a synthetic observation. Benchmark evaluation also requires the HUMANO simulator, SONIC decoder and evaluation assets.

The [reproduction guide](docs/humano.md) covers data preparation, all eight Per-Suite runs, Joint training and evaluation under eight conditions. Each [training configuration](humano/configs/) sets both the training budget and the checkpoint to export. The learning rate schedule uses the full budget even when the export step comes earlier.

## Unitree G1 with Dex3

The example creates a synthetic MP4/NPZ pair, trains for two steps and starts the ZeroMQ server. Use fresh paths for `data/example` and `outputs/example`.

```bash
python scripts/example_g1.py data/example
heron-train --profile g1 --data data/example --output outputs/example \
  --steps 2 --warmup 1 --batch-size 2 --repeats 2 --workers 0 --attention sdpa
heron-g1 --checkpoint outputs/example/step-000002.safetensors --attention sdpa
```

In a second terminal, activate the same environment and run `python scripts/test_g1.py`. The client checks the six overlapping frames and encodes SONIC packets locally.

**Do not use the example checkpoint to control hardware.** This integration has been tested with synthetic demonstrations and local requests. Physical robot operation and equivalence to the original G1 training run remain unverified. The [G1 guide](docs/g1.md) describes the data format, session resets and external controller requirements.

## CPU tests

With the shared dependencies installed, run the suite from the source tree. The 29 tests use CPU tensors and bundled metadata. They require no model weights, demonstrations or simulator.

```bash
python -m pip install pytest omegaconf==2.3.1
python -m pytest -q tests
```

[Interface tests](tests/test_contracts.py) cover state ordering, action windows, packet layout and session continuity. [Reproduction tests](tests/test_reproduction.py) check the nine training configurations, sampling, scoring, gradient handling, loss logging, action layouts and checkpoint compatibility. For a two-step GPU comparison against the reference runs, see [verification scope](docs/humano.md#verification-scope).

## Source layout

| Path | Contents |
| --- | --- |
| [`src/heron_e0/`](src/heron_e0/) | Model loading and inference, G1 training, policy servers and clients |
| [`humano/data_specs/`](humano/data_specs/) | Episode metadata, augmentation rules and normalization statistics |
| [`scripts/`](scripts/) | Checkpoint verification, synthetic data and service checks |

### HUMANO training modules

[`humano/launch.py`](humano/launch.py) selects the data loader for each experiment and starts [`finetune.py`](humano/engine/finetune.py). Paths below are relative to [`humano/engine/`](humano/engine/).

| Module | Role |
| --- | --- |
| [`finetune.py`](humano/engine/finetune.py) | Fine-tuning with separate loss terms for the body and hands |
| [`raw/dataset.py`](humano/engine/raw/dataset.py) · [`masked/dataset.py`](humano/engine/masked/dataset.py) · [`action_window.py`](humano/engine/action_window.py) | Raw and masked observations with 40-step action windows |
| [`training_recipe.py`](humano/engine/training_recipe.py) · [`e0core/data/data_sampling.py`](humano/engine/e0core/data/data_sampling.py) · [`e0core/data/batching.py`](humano/engine/e0core/data/batching.py) | Augmentation, episode sampling and batch assembly |
| [`model_init.py`](humano/engine/model_init.py) · [`e0core/models/policy.py`](humano/engine/e0core/models/policy.py) · [`e0core/online/observation_history.py`](humano/engine/e0core/online/observation_history.py) | Weight initialization, the training policy and state history |
| [`e0core/schema/action_layout.py`](humano/engine/e0core/schema/action_layout.py) | Action channels and conversion of older layouts |
| [`e0core/training/trainer.py`](humano/engine/e0core/training/trainer.py) · [`e0core/training/optimizer.py`](humano/engine/e0core/training/optimizer.py) · [`e0core/training/checkpointing.py`](humano/engine/e0core/training/checkpointing.py) | Training loop, learning rate schedule and checkpoint I/O |

The training wrapper is `HeronE0Policy`. HUMANO checkpoints keep the `student` key and the `e0core.action_expert.` parameter prefix so existing export tools can read them.

The run manifest hashes the source of `vision.py`. The updated import in [`masked/vision.py`](humano/engine/masked/vision.py) changes `manifest_sha256` for masked runs. The augmentation rules and sampling seeds are unchanged.

## License

Original Heron-E0 code is released under the [MIT License](LICENSE). The distribution also includes code under the [Apache License 2.0](licenses/Apache-2.0.txt). Its [package metadata](pyproject.toml) uses the SPDX expression `MIT AND Apache-2.0`. See [NOTICE.md](NOTICE.md) for attribution and the terms that apply to individual components.
