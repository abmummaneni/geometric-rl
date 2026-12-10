"""Evaluate a torus-mixing PPO checkpoint and update its run scores."""

import argparse
import csv
import hashlib
import inspect
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from torus_mixing_env import HORIZON, comparison_fields

METRICS = ("var", "h_minus_one")
ACTION_SEEDS = (101, 102, 103)


def rollout(fields, env_id, model, action_seed):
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
            actions, _ = model.predict(np.stack(states), deterministic=action_seed is None)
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
    signature.update(Path(__file__).with_name("torus_mixing_env.py").read_bytes())
    signature.update(inspect.getsource(rollout).encode())
    signature.update(json.dumps([run, ACTION_SEEDS, METRICS], sort_keys=True).encode())
    key = signature.hexdigest()
    path = run_dir / "evaluation.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if data["key"].item() == key:
                return data["values"]
    model = PPO.load(checkpoint, device="cpu")
    values = np.stack([rollout(fields, run["env_id"], model, seed) for seed in (None, *ACTION_SEEDS)])
    with TemporaryDirectory(dir=run_dir) as tmp:
        staging = Path(tmp) / path.name
        np.savez_compressed(staging, key=key, values=values, action_seeds=ACTION_SEEDS,
                            fields=list(fields), metrics=METRICS)
        staging.replace(path)
    return values


def write_checkpoint_scores(directory):
    """Refresh the learning curve from all successfully evaluated checkpoints."""
    rows = []
    for path in directory.glob("*/evaluation.npz"):
        run = json.loads(path.with_name("run.json").read_text())
        if run["algorithm"] != "ppo":
            continue
        with np.load(path, allow_pickle=False) as result:
            values = result["values"]
            action_seeds = result["action_seeds"]
        for mode, final in [("deterministic", values[:1, -1]), ("sampled", values[1:, -1])]:
            variance, h_minus_one = final.mean(axis=(0, 1))
            rows.append(dict(training_transitions=run["transitions"], algorithm=run["algorithm"],
                             objective=run["objective"], training_seed=run["seed"],
                             architecture="x".join(map(str, run["hidden_layers"])), action_mode=mode,
                             fields=final.shape[1], rollouts_per_field=len(final), episode_steps=run["horizon"],
                             mean_final_var_fraction=float(variance), mean_final_h_minus_one_fraction=float(h_minus_one),
                             action_seeds=" ".join(map(str, action_seeds)) if mode == "sampled" else "",
                             checkpoint=path.parent.name))
    if not rows:
        raise ValueError(f"No evaluated checkpoints in {directory}")
    rows.sort(key=lambda row: (row["training_transitions"], row["checkpoint"], row["action_mode"]))
    best = {mode: min((row for row in rows if row["action_mode"] == mode),
                      key=lambda row: row["mean_final_var_fraction"]) for mode in ("deterministic", "sampled")}
    output = directory / "checkpoint_performance.csv"
    best_path = directory / "best_variance_checkpoints.json"
    with TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp) / output.name
        staging_best = Path(tmp) / best_path.name
        with staging.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        staging_best.write_text(json.dumps(best, indent=2) + "\n")
        staging.replace(output)
        staging_best.replace(best_path)
    return output


def evaluate_checkpoint(directory):
    run = json.loads((directory / "run.json").read_text())
    if run["algorithm"] != "ppo":
        raise ValueError("Expected a PPO checkpoint")
    all_fields = comparison_fields(run["grid"][0])
    fields = {name: all_fields[name] for name in run["fields"]}
    torch.set_num_threads(1)
    values = checkpoint_rollouts(directory, run, fields)
    var_det, h_det = values[0, -1].mean(axis=0)
    var_sampled, h_sampled = values[1:, -1].mean(axis=(0, 1))
    print(f"Evaluated {run['transitions']:,} transitions. "
          f"Variance remaining: {var_det:.5%} deterministic, {var_sampled:.5%} sampled. "
          f"H^-1 remaining: {h_det:.3%} deterministic, {h_sampled:.3%} sampled.", flush=True)
    return write_checkpoint_scores(directory.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="directory containing model.zip and run.json")
    print(evaluate_checkpoint(parser.parse_args().checkpoint))
