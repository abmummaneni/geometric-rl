"""Train PPO and SAC on torus-mixing rewards and save policies and episode metrics."""

import argparse
import csv
import json
from contextlib import closing
from functools import partial
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from initial_conditions import comparison_fields
from torus_mixing_env import ENV_IDS, HORIZON
from visualization import save_rollout_video

HIDDEN_LAYERS = [512, 512, 256]
REWARD_SCALES = {"variance-drop": 100_000, "h-minus-one": 10_000,
                 "log-variance": 1, "log-h-minus-one": 1}


def training_env(dye, objective="variance-drop"):
    env = Monitor(gym.make(ENV_IDS[objective], dye0=dye))
    scale = REWARD_SCALES[objective]
    # Keep the physical return in Monitor, and scale small drops for the learner.
    return gym.wrappers.TransformReward(env, lambda reward: scale * reward) if scale != 1 else env


class EpisodeMetrics(BaseCallback):
    def __init__(self, field_names):
        super().__init__()
        self.field_names = list(field_names)
        self.rows = []

    def _on_step(self):
        for index, info in enumerate(self.locals["infos"]):
            if "episode" in info:
                # DummyVecEnv resets to the same initial field in this slot.
                initial = self.training_env.reset_infos[index]
                self.rows.append(dict(transitions=self.num_timesteps, field=self.field_names[index],
                                      episode_return=info["episode"]["r"], length=info["episode"]["l"],
                                      initial_var=initial["var"], final_var=info["var"],
                                      initial_h_minus_one=initial["h_minus_one"],
                                      final_h_minus_one=info["h_minus_one"]))
        return True

    def save(self, path):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["transitions", "field", "episode_return", "length",
                                                       "initial_var", "final_var", "initial_h_minus_one",
                                                       "final_h_minus_one"])
            writer.writeheader()
            writer.writerows(self.rows)


def train(algorithm, fields, steps, seed, objective="variance-drop", *, run_dir=None, video=True,
          hidden_layers=HIDDEN_LAYERS):
    budgets = [steps] if isinstance(steps, int) else list(steps)
    if not budgets or budgets != sorted(set(budgets)) or budgets[0] <= 0:
        raise ValueError("Training budgets must be positive and strictly increasing")
    if not hidden_layers or any(width <= 0 for width in hidden_layers):
        raise ValueError("Hidden layer widths must be positive")
    # SB3 finishes whole rollout batches. Require exact intermediate milestones.
    batch = len(fields) * (256 if algorithm == "ppo" else 1)
    if any(target % batch for target in budgets[:-1]):
        raise ValueError(f"Intermediate checkpoints for {algorithm.upper()} must be multiples of {batch}")
    arch = "x".join(map(str, hidden_layers))
    torch.set_num_threads(2 if algorithm == "ppo" else 1)
    with closing(DummyVecEnv([partial(training_env, dye, objective) for dye in fields.values()])) as env:
        settings = dict(policy="MlpPolicy", env=env, device="cpu", seed=seed, verbose=1,
                        gamma=1.0 if env.envs[0].unwrapped.log_reward else 0.99,
                        policy_kwargs={"net_arch": list(hidden_layers)})
        if algorithm == "ppo":
            model = PPO(**settings, n_steps=256, batch_size=256)
        else:
            model = SAC(**settings, buffer_size=65_536, learning_starts=4096, batch_size=128,
                        ent_coef="auto_0.05")
        history = EpisodeMetrics(fields) if run_dir is not None else None
        for target in budgets:
            model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=model.num_timesteps == 0,
                        callback=history, log_interval=16 if algorithm == "ppo" else 128)
            variant = {"variance-drop": "", "log-variance": "_logvar_g1"}.get(objective, f"_{objective}")
            name = f"{algorithm}_torus_mixing_{len(fields)}fields_{arch}_{model.num_timesteps}steps{variant}_seed{seed}"
            if run_dir is None:
                path = Path("models") / f"{name}.zip"
            else:
                prefix = f"{algorithm}_{objective}"
                suffix = f"{model.num_timesteps}steps_seed{seed}"
                folder = Path(run_dir) / f"{prefix}_{arch}_{suffix}"
                # Re-running a pre-sweep experiment updates its original checkpoint.
                old = Path(run_dir) / f"{prefix}_{suffix}"
                metadata = old / "run.json"
                if metadata.exists() and json.loads(metadata.read_text())["hidden_layers"] == list(hidden_layers):
                    folder = old
                path = folder / "model.zip"
            path.parent.mkdir(parents=True, exist_ok=True)
            model.save(path)
            if history is not None:
                history.save(path.with_name("episodes.csv"))
                first_field = next(iter(fields.values()))
                meta = dict(algorithm=algorithm, objective=objective, env_id=ENV_IDS[objective],
                            seed=seed, requested_transitions=target, transitions=model.num_timesteps,
                            horizon=HORIZON, fields=list(fields), grid=list(first_field.values.numpy("x,y").shape),
                            gamma=model.gamma, training_reward_scale=REWARD_SCALES[objective],
                            hidden_layers=list(hidden_layers), sb3_updates=model._n_updates)
                path.with_name("run.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"Saved {path}", flush=True)
    if video:
        output = (path.parent if run_dir is not None else Path("rollouts")) / f"{name}_sampled_seed{seed}.mp4"
        print(save_rollout_video(model, output, fields=fields, sample_seed=seed), flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("ppo", "sac", "both"), default="both")
    parser.add_argument("--objective", choices=(*ENV_IDS, "all"), default="variance-drop")
    parser.add_argument("--steps", type=int, nargs="+", default=[1_050_624], metavar="N",
                        help="increasing cumulative training budgets, with one saved checkpoint per budget")
    parser.add_argument("--arch", type=int, nargs="+", default=HIDDEN_LAYERS, metavar="WIDTH",
                        help="MLP hidden layer widths")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, help="save each checkpoint with its metadata and episode history")
    parser.add_argument("--no-video", action="store_true", help="skip recording sampled MP4 rollouts")
    args = parser.parse_args()
    fields = comparison_fields()
    for algorithm in (("ppo", "sac") if args.algo == "both" else (args.algo,)):
        for objective in (ENV_IDS if args.objective == "all" else (args.objective,)):
            print(f"Training {algorithm.upper()} on {objective}", flush=True)
            train(algorithm, fields, args.steps, args.seed, objective, run_dir=args.run_dir, video=not args.no_video,
                  hidden_layers=args.arch)


if __name__ == "__main__":
    main()
