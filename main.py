"""Train PPO to mix dye on a torus."""

import argparse
import csv
import json
import math
import subprocess
import sys
from contextlib import closing
from functools import partial
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from torus_mixing_env import ENV_IDS, HORIZON, comparison_fields
from visualization import save_rollout_video

ROLLOUT_STEPS = 256
REWARD_SCALES = {"variance-drop": 100_000, "h-minus-one": 10_000}
EPISODE_COLUMNS = ("transitions", "field", "episode_return", "length",
                   "initial_var", "final_var", "initial_h_minus_one", "final_h_minus_one")


def training_env(dye, objective):
    env = Monitor(gym.make(ENV_IDS[objective], dye0=dye))
    scale = REWARD_SCALES.get(objective, 1)
    # Monitor records the physical return before scaling small rewards for PPO.
    return gym.wrappers.TransformReward(env, lambda reward: scale * reward) if scale != 1 else env


class EpisodeMetrics(BaseCallback):
    def __init__(self, fields):
        super().__init__()
        self.fields = list(fields)
        self.rows = []

    def _on_step(self):
        for index, info in enumerate(self.locals["infos"]):
            if "episode" in info:
                # Each vector environment resets to its own starting field.
                initial = self.training_env.reset_infos[index]
                episode = info["episode"]
                self.rows.append((self.num_timesteps, self.fields[index], episode["r"], episode["l"],
                                  initial["var"], info["var"], initial["h_minus_one"], info["h_minus_one"]))
        return True

    def save(self, path):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(EPISODE_COLUMNS)
            writer.writerows(self.rows)


def train(args):
    fields = comparison_fields(args.grid_size)
    batch = len(fields) * ROLLOUT_STEPS
    if any(target % batch for target in args.steps[:-1]):
        raise ValueError(f"Intermediate checkpoints must be multiples of {batch:,} transitions")

    arch = "x".join(map(str, args.arch))
    history = EpisodeMetrics(fields)
    torch.set_num_threads(2)
    with closing(DummyVecEnv([partial(training_env, dye, args.objective) for dye in fields.values()])) as env:
        model = PPO("MlpPolicy", env, device="cpu", seed=args.seed, verbose=1,
                    gamma=1.0 if env.envs[0].unwrapped.log_reward else 0.99,
                    policy_kwargs={"net_arch": args.arch}, n_steps=ROLLOUT_STEPS, batch_size=ROLLOUT_STEPS,
                    learning_rate=args.learning_rate, n_epochs=args.epochs)
        for target in args.steps:
            model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=False,
                        callback=history, log_interval=16)
            name = (f"ppo_{args.objective}_{args.grid_size}x{args.grid_size}_{arch}_"
                    f"{model.num_timesteps}steps_seed{args.seed}")
            checkpoint = args.run_dir / name
            checkpoint.mkdir(parents=True, exist_ok=True)
            model.save(checkpoint / "model.zip")
            history.save(checkpoint / "episodes.csv")
            metadata = dict(algorithm="ppo", objective=args.objective, env_id=ENV_IDS[args.objective],
                            seed=args.seed, requested_transitions=target, transitions=model.num_timesteps,
                            horizon=HORIZON, fields=list(fields), grid=[args.grid_size] * 2,
                            gamma=model.gamma, training_reward_scale=REWARD_SCALES.get(args.objective, 1),
                            hidden_layers=args.arch, sb3_updates=model._n_updates,
                            learning_rate=args.learning_rate, n_epochs=args.epochs)
            (checkpoint / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"Checkpoint saved to {checkpoint}", flush=True)
            if args.evaluate_checkpoints:
                # Loading a checkpoint in another process preserves the learner's RNG state.
                evaluator = Path(__file__).with_name("evaluate.py")
                result = subprocess.run([sys.executable, str(evaluator), str(checkpoint)])
                if result.returncode:
                    print(f"Evaluation failed for {checkpoint}.", file=sys.stderr, flush=True)
    if not args.no_video:
        print(save_rollout_video(model, checkpoint / "rollout.mp4", fields=fields, sample_seed=args.seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--grid-size", type=int, default=64, help="grid width and height")
    parser.add_argument("--steps", type=int, nargs="+", default=[1_050_624], metavar="N",
                        help="one or more cumulative training budgets in transitions")
    parser.add_argument("--objective", choices=ENV_IDS, default="log-h-minus-one", help="reward objective")
    parser.add_argument("--seed", type=int, default=42, help="training seed")
    parser.add_argument("--arch", type=int, nargs="+", default=[512, 512, 256], metavar="WIDTH",
                        help="policy and value network hidden widths")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="constant PPO learning rate")
    parser.add_argument("--epochs", type=int, default=4, help="PPO update epochs per rollout")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/ppo"), help="checkpoint output directory")
    parser.add_argument("--evaluate-checkpoints", action="store_true", help="score each saved checkpoint")
    parser.add_argument("--no-video", action="store_true", help="skip the final rollout video")
    args = parser.parse_args()
    if args.steps[0] <= 0 or args.steps != sorted(set(args.steps)):
        parser.error("--steps must be positive and strictly increasing")
    if min(args.grid_size, args.epochs, *args.arch) <= 0:
        parser.error("--grid-size, --epochs, and --arch must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    train(args)


if __name__ == "__main__":
    main()
