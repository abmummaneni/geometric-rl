"""Evaluate a reward-comparison directory and plot mixing on common physical scales."""

import argparse
import csv
import hashlib
import inspect
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO, SAC

from initial_conditions import comparison_fields
from torus_mixing_env import ENV_ID, HORIZON

METRICS = ("var", "h_minus_one")
ACTION_SEEDS = (101, 102, 103)


def rollout(fields, env_id=ENV_ID, model=None, action_seed=None):
    """Return both metric fractions at reset and each step, including the terminal state."""
    with ExitStack() as stack:
        if action_seed is not None:
            stack.enter_context(torch.random.fork_rng(devices=[]))
            torch.manual_seed(action_seed)
        envs = [stack.enter_context(gym.make(env_id, dye0=field)) for field in fields.values()]
        states, initial_info = zip(*(env.reset() for env in envs))
        initial = np.array([[info[m] for m in METRICS] for info in initial_info])
        if np.any(initial <= 0):
            raise ValueError("Fractional evaluation requires nonuniform initial fields.")
        values = np.empty((HORIZON + 1, len(envs), len(METRICS)))
        values[0] = 1
        for step in range(1, HORIZON + 1):
            actions = (np.zeros((len(envs), 2), dtype=np.float32) if model is None else
                       model.predict(np.stack(states), deterministic=action_seed is None)[0])
            states = []
            for i, (env, action) in enumerate(zip(envs, actions, strict=True)):
                state, _, terminated, truncated, info = env.step(action)
                if (terminated or truncated) != (step == HORIZON):
                    raise RuntimeError(f"Unexpected episode boundary at step {step}")
                states.append(state)
                values[step, i] = [info[m] for m in METRICS]
        values[1:] /= initial
        return values


def checkpoint_rollouts(run_dir, run, fields):
    """Reuse completed rollouts when the checkpoint and evaluation protocol match."""
    checkpoint = run_dir / "model.zip"
    signature = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        signature.update(hashlib.file_digest(stream, "sha256").digest())
    for filename in ("torus_mixing_env.py", "initial_conditions.py"):
        signature.update(Path(__file__).with_name(filename).read_bytes())
    signature.update(inspect.getsource(rollout).encode())
    signature.update(json.dumps([run, ACTION_SEEDS, METRICS], sort_keys=True).encode())
    key = signature.hexdigest()
    path = run_dir / "evaluation.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data["key"].item() == key:
                return data["values"]
    model = {"ppo": PPO, "sac": SAC}[run["algorithm"]].load(checkpoint, device="cpu")
    values = np.stack([rollout(fields, run["env_id"], model, seed) for seed in (None, *ACTION_SEEDS)])
    with NamedTemporaryFile(dir=run_dir, suffix=".npz", delete=False) as temp:
        np.savez_compressed(temp, key=key, values=values, action_seeds=ACTION_SEEDS,
                            fields=list(fields), metrics=METRICS)
    Path(temp.name).replace(path)
    return values


def compare(directory):
    run_files = sorted(directory.glob("*/run.json"))
    if not run_files:
        raise ValueError(f"No saved runs in {directory}")
    runs = [(p.parent, json.loads(p.read_text())) for p in run_files]
    reference = runs[0][1]
    all_fields = comparison_fields(reference["grid"][0])
    fields = {name: all_fields[name] for name in reference["fields"]}
    for _, run in runs:
        if any(run[k] != reference[k] for k in ("horizon", "fields", "grid")):
            raise ValueError("Compared checkpoints must use matching horizons, fields, and grids.")

    torch.set_num_threads(1)
    output = directory / "comparison"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        with (staging / "rollouts.csv").open("w", newline="") as detail, (staging / "summary.csv").open("w", newline="") as summary:
            samples = csv.writer(detail)
            averages = csv.writer(summary)
            columns = ["algorithm", "objective", "training_seed", "training_transitions", "architecture"]
            fractions = ["var_fraction", "h_minus_one_fraction"]
            samples.writerow(columns + ["action_mode", "action_seed", "step", "field"] + fractions)
            averages.writerow(columns + ["action_mode", "rollouts_per_field", "episode_steps", "fields"]
                              + ["mean_final_" + f for f in fractions])

            def record_samples(identity, seed, values):
                for step, frame in enumerate(values):
                    samples.writerows([*identity, seed, step, field, *pair] for field, pair in zip(fields, frame, strict=True))

            baseline = rollout(fields)
            baseline_id = ["no-action", "diffusion", "", 0, "", "zero"]
            record_samples(baseline_id, "", baseline)
            averages.writerow([*baseline_id, 1, HORIZON, len(fields), *baseline[-1].mean(axis=0)])
            for run_dir, run in runs:
                algorithm, objective = run["algorithm"], run["objective"]
                values = checkpoint_rollouts(run_dir, run, fields)
                arch = "x".join(map(str, run["hidden_layers"]))
                for mode, seeds, trajectories in [("deterministic", (None,), values[:1]),
                                                  ("sampled", ACTION_SEEDS, values[1:])]:
                    identity = [algorithm, objective, run["seed"], run["transitions"], arch, mode]
                    for seed, trajectory in zip(seeds, trajectories, strict=True):
                        record_samples(identity, seed, trajectory)
                    mean_final = trajectories[:, -1].mean(axis=(0, 1))
                    averages.writerow([*identity, len(seeds), HORIZON, len(fields), *mean_final])
                print(f"Evaluated {run_dir.name}", flush=True)
        for name in ("rollouts.csv", "summary.csv"):
            (staging / name).replace(output / name)
    from comparison_plots import export_figures
    export_figures(directory)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="parent directory passed to main.py --run-dir")
    print(compare(parser.parse_args().run_dir))
