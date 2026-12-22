# Reproducing the HUMANO runs

Use a source checkout and the Python environment in the [installation guide](../README.md). Run commands from the repository root. Download the separate [pretrained bundle](model.md), put it in `checkpoints/base` and run `python scripts/check_base.py`. Keep Python assertions enabled. The initialization audit checks the frozen backbone, action projection, expanded parameter shapes and initial random projection. Use the recorded seed and software versions.

## Training inputs

Extract the 5,000 ID demonstrations from [HUMANO](https://modelscope.cn/datasets/SymbiosisRobotics/HUMANO) into `data/train`. The eight suite directories must be named `basic`, `advanced`, `spatial`, `object`, `movement`, `goal`, `long` and `condition`. Each task contains the original LeRobot metadata, Parquets and ego videos. For example, the bottle task has `data/train/basic/G1WholebodyGroundBottlePickTeleop/meta/info.json`. Keep eval data and HUMANO-Plus demonstrations outside this directory. Supply the same root to every command, including Per-Suite runs.

| Input | Model order |
|---|---|
| `observation.state` | 29 body positions, left 7, right 7. Reorder source slices as 0–21, 29–35, 22–28, 36–42. |
| `observation.projected_gravity` | Append three values to form the 46-channel state. |
| `observation.images.ego_view` | Full 640 × 360 RGB frame, Lanczos to 320 × 180, processor grid 320 × 192. |
| `meta/tasks.jsonl` | Task text selected by the recorded task index. |
| `action.motion_token` | 64 recorded SONIC channels. |
| `teleop.left_hand_joints`, `teleop.right_hand_joints` | Append seven absolute targets for each hand. |

The sampler draws an episode uniformly and then an eligible start uniformly. Targets begin at the observation frame and span 40 frames at 50 Hz. Only true episode ends allow final-action repetition. The masked loader maps each window back to its source RGB frame and excludes starts that would cross an interior gap. All 50 episodes per task participate.

## Data preparation

Raw runs can train directly from the ID data. Masked runs require the following preparation once on shared storage. To prepare a single suite, append e.g. `--suite goal`.

```bash
python humano/prepare.py --data data/train --cache outputs/frames
for name in basic advanced spatial object movement goal long condition joint; do
  python humano/launch.py "$name" --data data/train --cache outputs/frames --check || exit 1
done
```

Preparation checks every source Parquet and reconstructed array against the hashes in `humano/data_specs/manifest.json`. This preserves the original files. The full dataset has 3,664,860 frames, 58,506 excluded frames, 3,606,354 retained frames and 3,605,691 valid starts. The additional 663 excluded starts would cross a gap. Each preflight checks source file hashes, episode order, the video path paired with each demonstration, index sizes and per-channel statistics and compares eight samples with the underlying Parquets before checking the collated model shapes. A different dataset revision can fail these checks.

Video decoding works on demand. To populate an optional RGB cache before training, run the following on a filesystem with about 900 GiB free. Cache metadata binds each resized file to its source video SHA-256, route, length and write timestamp. Run the cache builder again after changing videos or when upgrading from a cache without metadata. Keep the cache read-only during training. To limit disk use, pass `--suite basic` or another suite. This cache stores resized images and deterministic transforms. The VLM still runs online and random color jitter is still sampled in training.

```bash
python humano/cache_rgb.py --data data/train --cache outputs/frames --workers 4
```

## Run configuration

| Run | Input | GPUs × samples per GPU | Eligible starts | Train steps | Export step |
|---|---|---:|---:|---:|---:|
| basic | Raw | 8 × 64 | 217,863 | 20,000 | 20,000 |
| advanced | Masked | 16 × 32 | 399,395 | 30,000 | 27,500 |
| spatial | Masked | 16 × 32 | 545,499 | 30,000 | 27,500 |
| object | Raw | 8 × 64 | 205,043 | 20,000 | 20,000 |
| movement | Masked | 16 × 32 | 235,083 | 30,000 | 25,000 |
| goal | Masked | 8 × 64 | 412,342 | 30,000 | 22,500 |
| long | Masked | 8 × 64 | 1,227,634 | 30,000 | 30,000 |
| condition | Raw | 8 × 64 | 379,450 | 20,000 | 20,000 |
| joint | Masked | 16 × 32 | 3,605,691 | 100,000 | 92,500 |

Each run starts from the same pretrained weights. The VLM is frozen. The action expert retains pretrained parameters in matching slices and expands the input, output and position tensors for the new layout. The loss combines the normalized body and hand errors with equal block weight. The optimizer sees a global batch of 512, with eight diffusion draws per observation, no gradient accumulation, 20% whole-state dropout, no state noise, BF16, gradient clipping at 0.5 and AdamW with betas (0.9, 0.95), epsilon 1e-8 and weight decay 1e-5. Seed 42 drives sampling.

* Raw runs use GR00T color jitter (0.3, 0.4, 0.5, 0.08), a 1,000-step linear warmup to 2e-4, constant LR thereafter and a checkpoint every 5,000 steps.
* Masked runs use the exact task and episode assignments in `humano/data_specs/policy.json`. An epoch/index draw keeps the original frame with probability 0.5 except for BallKick and DollyPush, which always use the assigned transform. Routes select color jitter, single-axis camera rotation or the benchmark Gaussian blur. Rotation uses a projective warp of the recorded frame. No scene is re-rendered. The color settings depend on the protocol and task. The LR warms up to 1e-4 over 1,000 steps, stays constant until step 20,000 for Per-Suite or 65,000 for Joint, then follows a cosine decay to 1e-5. Checkpoints are saved every 2,500 steps.

The full training budget determines the LR schedule. The export step in each JSON selects a checkpoint within that run. Keep the original budget even when the selected step is earlier.

## Launch and export

The following diagnostic runs two optimizer steps with one GPU, one observation per step and a shortened warmup. It checks initialization, training and serialization. Its output is excluded from the full evaluation driver.

```bash
python humano/launch.py basic --data data/train --smoke --output outputs/diagnostic
python humano/export.py basic --run outputs/diagnostic --smoke --output outputs/diagnostic.safetensors
```

For an eight-GPU run, set the name to basic, object, condition, goal or long. The default cache is `outputs/frames`. Use a fresh output directory on a filesystem supporting hard links.

```bash
name=basic
python humano/launch.py "$name" --data data/train --output "outputs/$name"
```

For advanced, spatial, movement or joint, run the following on **both** eight-GPU hosts. Set `MASTER_ADDR` to the reachable address of host zero and `NODE_RANK` to 0 or 1. Use identical code, base model and shared data, cache and output directories. Set the network interface for the local fabric if needed.

```bash
name=joint
python humano/launch.py "$name" --rank "${NODE_RANK:?}" --master-addr "${MASTER_ADDR:?}" \
  --port 29500 --data data/train --output "outputs/$name"
```

The launch script verifies the frozen base against `docs/base.sha256` and resolves Accelerate and DeepSpeed settings from `humano/configs`. Run from a fresh shell with no site-specific defaults. The launcher discards inherited training overrides except for the optional trusted shell hook `HERON_E0_SITE_DEFAULTS`. The output directory must be new or empty.

The supported training entry point is `humano/launch.py`. Shared engine modules also contain optional paths from other experiments, including lazy motion references, SMPL-H kinematics, done prediction and a separate inference session. Those extensions are outside the nine HUMANO configurations and their dependencies are not bundled. For inference use `heron-humano`.

Inspect `init_audit.json`, `config.json`, `norm.json`, `train_metrics.jsonl`, `batch_indices/` and `checkpoints/` in each output directory. Checkpoints are for inference and weight export. They do not include a full optimizer restart state.

Export once per run using its name. This verifies the model family, step, batch layout, shape metadata and normalization. It bundles the 471 action-head tensors and four statistics. Keep the frozen base available to the server.

```bash
python humano/export.py "$name" --run "outputs/$name" --output "outputs/policies/$name.safetensors"
```

## Policy and simulator

For an individual test, start the server and run `python scripts/test_humano.py` in a second terminal. The HTTP policy returns 40 × 78 float32 actions using four integration steps. Keep one sequential session per server. The HTTP and ZeroMQ endpoints default to loopback and have no client authentication. Keep them on a trusted local host.

```bash
heron-humano --checkpoint outputs/policies/basic.safetensors --port 22085
```

Install [HUMANO](https://github.com/Symbiosis-Robotics/HUMANO) with its simulator, SONIC decoder and evaluation assets in a separate environment. The CLI arguments were checked against upstream revision `e1017f560b9639d59bf56ab0e625257290f3e276`. Point `SIM_PYTHON` at that environment's interpreter. The wrapper expects `data/eval/id` and `data/eval/ood/<condition>` under the simulator checkout. Use the simulator's required runtime environment and graphics drivers.

```bash
export HUMANO_ROOT=/path/to/HUMANO
export SIM_PYTHON=/path/to/simulator/environment/bin/python
SUITE=basic TASK=G1WholebodyGroundBottlePickTeleop COND=id \
  OUT=outputs/bottle-id bash scripts/eval_humano.sh
```

### Full evaluation

Stop the manual server first. The following driver starts its own servers and runs the upstream CLI. Per-Suite needs the eight exported policies. Joint needs only `joint.safetensors`. The driver checks the server process ID, checkpoint digest and action shape before launching the simulator. Each policy is fixed across ID and OOD. Use `--plan` to list the workload without launching the simulator. To parallelize, assign nonoverlapping suites with `--suite` on separate GPUs and use a distinct port for each local process. All workers must share the same output root. Run `--score` once all suites finish.

```bash
python humano/evaluate.py --protocol per-suite --out outputs/eval
python humano/evaluate.py --protocol joint --out outputs/eval
python humano/evaluate.py --protocol per-suite --out outputs/eval --score
python humano/evaluate.py --protocol joint --out outputs/eval --score
```

Each protocol runs 100 tasks × 8 conditions × 25 episodes. The CLI uses native SONIC, Dex3, MuJoCo with Isaac rendering, seed 42, start index 0, one worker, a success threshold of 0.9 and the benchmark time budgets. Only Movement receives `--movement`. The output includes `eval_resume.json`, `eval_metrics.jsonl` and a policy hash for every task and condition. Re-running the command skips verified cells. Quarantine an interrupted cell outside the output tree before retrying. The scorer rejects missing or duplicate episodes and mismatched settings. See `outputs/eval/<protocol>/summary.json`.

The ID task score weights all 2,500 episodes equally. The ID suite score averages the eight suite rates equally. OOD weights all 17,500 episodes across seven shifts equally.

## Verification scope

The reference logs contain 840/2,500 ID and 3,997/17,500 OOD successes for Per-Suite, and 806/2,500 ID and 4,193/17,500 OOD for Joint. These are historical observations. A new training run and physics simulation can differ.

The release was checked against the original data indices and normalization for all nine runs, 31,000 logged LR values and the nine exported policies. A reduced two-episode fixture was used to compare the original and released trainers on a single GPU for two updates each on Basic and Joint. All updated action-head tensors matched exactly. For both policies, two seeded inference inputs also matched the original server exactly. These checks do not include a fresh distributed training run or a fresh 40,000-episode simulation.

Run the following for the same two-step regression check using the first two Basic ground bottle episodes. It copies only these two demonstrations into a separate diagnostic directory, runs both recipes and records losses and weight digests in `parity.json`. The reference losses on an RTX 4090 were 4.395595 and 4.333247 for Basic and 4.641038 and 4.359939 for Joint. Floating-point kernels may differ across GPUs. Add `--require-exact` to fail on any change to the 471 tensors.

```bash
python humano/parity.py --data data/train --output outputs/parity
```
