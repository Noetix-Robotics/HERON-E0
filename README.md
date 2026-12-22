# Heron-E0

Heron-E0 predicts whole-body motion and two dexterous hand commands from a single egocentric RGB frame, an instruction and the robot state. This repository includes a pretrained model interface, an action-head trainer and two policy servers.

| Interface | HUMANO | Unitree G1 with Dex3 |
|---|---|---|
| Input | 640 × 360 RGB, 46 state values | 256 × 256 RGB, 43 state values |
| Action | 64 SONIC channels and 14 hand joints | 64 SONIC channels and 14 hand joints |
| Horizon at 50 Hz | 40 frames | 32 frames, 26-frame stride |
| Euler integration | 4 steps | 8 steps |
| Deployment | [HTTP benchmark service](docs/humano.md) | [ZeroMQ policy service](docs/g1.md) |

## Installation

Use Linux, Python 3.10 and a BF16 CUDA GPU. The following configuration was exercised on a 24 GB RTX 4090. Run all examples from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -r humano/requirements.txt
python -m pip install -e .
MAX_JOBS=4 python -m pip install flash-attn==2.8.3.post1 --no-build-isolation
```

HUMANO training uses FlashAttention 2. Building it from source requires a matching CUDA toolkit. The G1 reference trainer and the policy servers also accept `--attention sdpa` for compatibility. Use the full source checkout for HUMANO training.

## Pretrained model

Place the separate [model bundle](docs/model.md) at `checkpoints/base/`. The bundle includes the adapted Qwen3-VL backbone, processor, action expert and architecture. The loader reads local files only. Git excludes the model bundle and default output directories. A source checkout alone cannot run training or inference without the weights.

```bash
python scripts/check_base.py
```

This checks file hashes and loads every action tensor into the base model and both downstream layouts. Use a fresh output directory for each run.

## HUMANO reproduction

Follow the [reproduction guide](docs/humano.md) for the eight Per-Suite runs, the Joint run, export and evaluation. Each configuration specifies the training budget and the separate checkpoint step used for evaluation. Training uses the experiment's data loader, online frozen vision-language model, pretrained action head, flow matching loss and Accelerate with DeepSpeed ZeRO-2.

```bash
python humano/launch.py basic --data data/train --dry-run
python humano/launch.py basic --data data/train --check
python humano/launch.py basic --data data/train --output outputs/basic
python humano/export.py basic --run outputs/basic --output outputs/policies/basic.safetensors
```

## G1 reference integration

The following exercise creates a synthetic G1 episode and takes two optimizer steps. It checks the software path only. Do not use the resulting policy for hardware control.

```bash
python scripts/example_g1.py data/example
heron-train --profile g1 --data data/example --output outputs/example \
  --steps 2 --warmup 1 --batch-size 2 --repeats 2 --workers 0
heron-g1 --checkpoint outputs/example/step-000002.safetensors
```

Run `python scripts/test_g1.py` from a second terminal in the same environment. The test checks the six shared frames across two consecutive predictions and encodes the resulting packets locally.

See the [G1 data and deployment guide](docs/g1.md). The G1 path has been tested on synthetic demonstrations. It has not been matched to the original G1 training snapshot or verified on a physical robot.

## Tests and license

Run `python -m pip install pytest` and `python -m pytest -q tests` for CPU tests. The GPU checks in the deployment guides require a trained checkpoint.

Original Heron-E0 contributions are released under [MIT](LICENSE). See [third-party notices](NOTICE.md) for included components.
