"""Run or score the complete 100-task HUMANO evaluation grid."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from integrity import file_digest, verify_base
from launch import HERE, SUITES

SHIFTS = (
    "id",
    "distractor",
    "lighting",
    "background",
    "camera",
    "language",
    "sensor_noise",
    "robot_initial",
)
TASKS = json.loads((HERE / "data_specs/policy.json").read_text())["tasks"]
EPISODES = {f"episode_{i}" for i in range(25)}


def cells(suite=None):
    for name in sorted(TASKS):
        group, task = name.split("/")
        if not suite or suite == group:
            for shift in SHIFTS:
                yield group, shift, task


def data_condition(shift):
    return shift if shift == "id" else "ood/" + shift


def read_cell(path, group, shift, task):
    record = json.loads((path / "eval_resume.json").read_text())
    required = dict(
        env_id=f"humano/{task}-v0",
        policy="remote",
        split="eval",
        data_format="lerobot",
        sim_mode="mujoco_isaac",
        num_episodes=25,
        episode_start=0,
        num_workers=1,
        seed=42,
        wbc_controller="sonic",
        success_criteria=0.9,
        max_episode_steps=None,
    )
    for key, value in required.items():
        if key not in record or record[key] != value:
            raise ValueError(f"{path}: unexpected {key}")
    suffix = Path("eval", data_condition(shift), group, task).parts
    if Path(record["data_dir"]).parts[-len(suffix) :] != suffix:
        raise ValueError(f"{path}: wrong evaluation data")
    episodes = {}
    for line in (path / "eval_metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        episode = row["episode"]
        if episode in episodes or episode not in EPISODES or type(row["success"]) is not bool:
            raise ValueError(f"{path}: duplicate or invalid episode {episode}")
        episodes[episode] = row["success"]
    if set(episodes) != EPISODES:
        raise ValueError(f"{path}: expected 25 unique episodes")
    return sum(episodes.values())


def aggregate(counts):
    if set(counts) != set(cells()):
        raise ValueError("A full report needs 100 tasks and all eight conditions")
    shifts = defaultdict(list)
    suites = defaultdict(list)
    for (group, shift, task), count in counts.items():
        if not isinstance(count, int) or not 0 <= count <= 25:
            raise ValueError((group, shift, task, count))
        shifts[shift].append(count)
        if shift == "id":
            suites[group].append(count)

    def rate(values):
        return {"success": sum(values), "episodes": 25 * len(values), "percent": 4 * mean(values)}

    return {
        "id_task": rate(shifts["id"]),
        "id_suite_percent": mean(4 * mean(x) for x in suites.values()),
        "suites": {s: rate(v) for s, v in suites.items()},
        "ood": rate([x for shift in SHIFTS[1:] for x in shifts[shift]]),
        "shifts": {s: rate(shifts[s]) for s in SHIFTS[1:]},
    }


def check_identity(status, pid, fingerprint):
    expected = {
        "status": "ok",
        "pid": pid,
        "baseline": "Heron-E0",
        "action_shape": [40, 78],
        "checkpoint_sha256": fingerprint,
    }
    if any(status.get(k) != v for k, v in expected.items()):
        raise RuntimeError("The HTTP service is not the requested policy process")


@contextmanager
def serve(path, port, fingerprint):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    proc = subprocess.Popen(
        [sys.executable, "-m", "heron_e0.humano", "--checkpoint", str(path), "--port", str(port)],
        cwd=HERE.parent,
    )
    try:
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(180):
            if proc.poll() is not None:
                raise RuntimeError("Policy exited during initialization")
            try:
                with direct.open(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                    check_identity(json.load(response), proc.pid, fingerprint)
                    break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Policy did not start")
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def verify_model(path, name):
    from safetensors import safe_open

    cfg = json.loads((HERE / "configs" / (name + ".json")).read_text())
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if any(
            meta.get(k) != v
            for k, v in dict(
                model="Heron-E0", profile="humano", suite=name, step=str(cfg["checkpoint"])
            ).items()
        ):
            raise ValueError(f"Wrong model or checkpoint step for {name}")
    return file_digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=["per-suite", "joint"], required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policies", type=Path, default=Path("outputs/policies"))
    parser.add_argument("--suite", choices=SUITES[:-1])
    parser.add_argument("--port", type=int, default=22085)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.score and (args.suite or args.plan):
        parser.error("Score the complete protocol without --suite or --plan")
    root = args.out.resolve() / args.protocol
    jobs = defaultdict(list)
    for group, shift, task in cells(args.suite):
        model = "joint" if args.protocol == "joint" else group
        jobs[model].append((group, shift, task))
    counts = {}
    if not (args.plan or args.score):
        if not os.environ.get("HUMANO_ROOT"):
            parser.error("Set HUMANO_ROOT to the simulator checkout before running evaluations")
        verify_base(HERE.parent / "checkpoints/base")
    for model, items in jobs.items():
        if args.plan:
            print(model, len(items), "tasks × conditions,", 25 * len(items), "episodes")
            continue
        policy = (args.policies / (model + ".safetensors")).resolve()
        fingerprint = verify_model(policy, model)
        pending = []
        for key in items:
            path = root.joinpath(*key)
            stamp = path / "policy.sha256"
            if path.exists() or args.score:
                if stamp.read_text().strip() != fingerprint:
                    raise ValueError(f"Model mismatch in {path}")
                counts[key] = read_cell(path, *key)
            else:
                pending.append(key)
        if not pending:
            continue
        with serve(policy, args.port, fingerprint) as proc:
            for group, shift, task in pending:
                path = root / group / shift / task
                env = os.environ.copy()
                env.pop("PYTHONPATH", None)
                env.update(
                    HOST="127.0.0.1",
                    PORT=str(args.port),
                    EPISODES="25",
                    TASK=task,
                    SUITE=group,
                    COND=data_condition(shift),
                    OUT=str(path),
                    NO_PROXY="localhost,127.0.0.1",
                    no_proxy="localhost,127.0.0.1",
                )
                subprocess.run(
                    ["bash", str(HERE.parent / "scripts/eval_humano.sh")], env=env, check=True
                )
                if proc.poll() is not None:
                    raise RuntimeError("Policy process exited during evaluation")
                counts[group, shift, task] = read_cell(path, group, shift, task)
                (path / "policy.sha256").write_text(fingerprint + "\n")
    if not args.suite and not args.plan:
        result = json.dumps(aggregate(counts), indent=2)
        (root / "summary.json").write_text(result + "\n")
        print(result)


if __name__ == "__main__":
    main()
