# Heron-E0 pretrained weights

The base checkpoint pairs a Qwen3-VL-4B vision-language model with a 16-layer flow-matching transformer. Both are stored in BF16 Safetensors. The tokenizer and processor live alongside the vision-language model.

```text
checkpoints/base/
├── action.safetensors
├── architecture.json
├── SHA256SUMS
└── vlm/
    ├── config.json
    ├── model.safetensors.index.json
    ├── model-00001-of-00002.safetensors
    ├── model-00002-of-00002.safetensors
    └── processor and tokenizer files
```

The original head accepts 29 joint positions and predicts 32 steps of 64 motion channels. The downstream head uses 64 state slots, 256 action slots and five zero goal tokens. It copies existing projection weights into the corresponding slices, extends the position table and initializes additional channels. Supervision covers the first 78 action slots. Only post-training introduces hand targets.

```python
from heron_e0.model import load_head, HUMANO, G1

base = load_head("checkpoints/base")
benchmark_head = load_head("checkpoints/base", HUMANO)
robot_head = load_head("checkpoints/base", G1)
```

The bundle is about 8.9 GiB. Verify it with `python scripts/check_base.py` from the source checkout. The public checksum manifest is `docs/base.sha256`. Tied language embeddings have a single stored copy.

This is an initialization checkpoint. A policy server additionally needs an action head fine-tuned on the target data and its state and action normalization. No task-specific policies, datasets, optimizer state, tracking logs or robot controller weights are bundled.
