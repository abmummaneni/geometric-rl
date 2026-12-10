"""Train PPO and SAC on torus-mixing rewards and save policies and episode metrics."""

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
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import FloatSchedule, LinearSchedule
from stable_baselines3.common.vec_env import DummyVecEnv

from torus_mixing_env import ENV_IDS, HORIZON, comparison_fields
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


def segment_learning_rate(initial, final, start, target, last_target):
    """Map SB3's per-segment progress to the full fine-tuning budget."""
    slope = (final - initial) / (last_target - start)
    # SB3 measures progress from transition zero up to the current segment's target,
    # even when .learn() continues from a checkpoint partway through that interval.
    return LinearSchedule(initial - slope * start, initial + slope * (target - start), end_fraction=1.0)


def train(algorithm, fields, steps, seed, objective="variance-drop", *, run_dir=None, video=True,
          hidden_layers=HIDDEN_LAYERS, evaluate_checkpoints=False, warm_start=None, ppo_options=None,
          final_learning_rate=None):
    budgets = [steps] if isinstance(steps, int) else list(steps)
    if not budgets or budgets != sorted(set(budgets)) or budgets[0] <= 0:
        raise ValueError("Training budgets must be positive and strictly increasing")
    if not hidden_layers or any(width <= 0 for width in hidden_layers):
        raise ValueError("Hidden layer widths must be positive")
    if evaluate_checkpoints and run_dir is None:
        raise ValueError("Checkpoint evaluation requires a run directory")
    if algorithm != "ppo" and (warm_start is not None or ppo_options or final_learning_rate is not None):
        raise ValueError("Warm starts and custom PPO settings require --algo ppo")
    ppo_options = ppo_options or {}
    initial_learning_rate = ppo_options.get("learning_rate", 3e-4)
    if final_learning_rate is not None and not (0 < final_learning_rate <= initial_learning_rate):
        raise ValueError("The final learning rate must be positive and at most the initial rate")
    # SB3 finishes whole rollout batches. Require exact intermediate milestones.
    batch = len(fields) * (256 if algorithm == "ppo" else 1)
    if any(target % batch for target in budgets[:-1]):
        raise ValueError(f"Intermediate checkpoints for {algorithm.upper()} must be multiples of {batch}")
    arch = "x".join(map(str, hidden_layers))
    grid = list(next(iter(fields.values())).values.numpy("x,y").shape)
    torch.set_num_threads(2 if algorithm == "ppo" else 1)
    with closing(DummyVecEnv([partial(training_env, dye, objective) for dye in fields.values()])) as env:
        settings = dict(policy="MlpPolicy", env=env, device="cpu", seed=seed, verbose=1,
                        gamma=1.0 if env.envs[0].unwrapped.log_reward else 0.99,
                        policy_kwargs={"net_arch": list(hidden_layers)})
        if warm_start is not None:
            warm_start = Path(warm_start).resolve()
            source = json.loads(warm_start.with_name("run.json").read_text())
            source_setup = (source["algorithm"], source["objective"], source["hidden_layers"],
                            source["fields"], source["grid"])
            if source_setup != (algorithm, objective, list(hidden_layers), list(fields), grid):
                raise ValueError("Warm start requires a checkpoint with the same algorithm, objective, network, fields, and grid")
            model = PPO.load(warm_start, env=env, device="cpu", seed=seed, **ppo_options)
            if model.num_timesteps != source["transitions"]:
                raise ValueError("Warm-start checkpoint and its run metadata disagree on transition count")
        elif algorithm == "ppo":
            model = PPO(**settings, n_steps=256, batch_size=256, **ppo_options)
        else:
            model = SAC(**settings, buffer_size=65_536, learning_starts=4096, batch_size=128,
                        ent_coef="auto_0.05")
        history = EpisodeMetrics(fields) if run_dir is not None else None
        starting_steps = model.num_timesteps
        last_target = starting_steps + math.ceil(budgets[-1] / batch) * batch
        for budget in budgets:
            target = starting_steps + budget
            if final_learning_rate is not None:
                schedule_target = min(starting_steps + math.ceil(budget / batch) * batch, last_target)
                model.learning_rate = segment_learning_rate(initial_learning_rate, final_learning_rate,
                                                            starting_steps, schedule_target, last_target)
                model.lr_schedule = FloatSchedule(model.learning_rate)
                target = schedule_target
            model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=model.num_timesteps == 0,
                        callback=history, log_interval=16 if algorithm == "ppo" else 128)
            variant = {"variance-drop": "", "log-variance": "_logvar_g1"}.get(objective, f"_{objective}")
            size = "" if grid == [32, 32] else f"_{grid[0]}x{grid[1]}"
            name = (f"{algorithm}_torus_mixing_{len(fields)}fields{size}_{arch}_"
                    f"{model.num_timesteps}steps{variant}_seed{seed}")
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
                meta = dict(algorithm=algorithm, objective=objective, env_id=ENV_IDS[objective],
                            seed=seed, requested_transitions=starting_steps + budget, transitions=model.num_timesteps,
                            horizon=HORIZON, fields=list(fields), grid=grid,
                            gamma=model.gamma, training_reward_scale=REWARD_SCALES[objective],
                            hidden_layers=list(hidden_layers), sb3_updates=model._n_updates)
                if algorithm == "ppo":
                    meta.update(learning_rate=model.policy.optimizer.param_groups[0]["lr"],
                                n_epochs=model.n_epochs, target_kl=model.target_kl)
                if warm_start is not None:
                    meta.update(warm_start=str(warm_start), starting_transitions=starting_steps,
                                fine_tuning_transitions=model.num_timesteps - starting_steps)
                path.with_name("run.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"Saved {path}", flush=True)
            if evaluate_checkpoints:
                # Loading a saved SB3 model can reseed PyTorch and NumPy.
                # Keep evaluation in a separate process from the learner.
                evaluator = Path(__file__).with_name("evaluate.py")
                result = subprocess.run([sys.executable, str(evaluator), str(path.parent)])
                if result.returncode:
                    print(f"Evaluation failed for {path.parent}. Training will continue.", file=sys.stderr, flush=True)
    if video:
        output = (path.parent if run_dir is not None else Path("rollouts")) / f"{name}_sampled_seed{seed}.mp4"
        print(save_rollout_video(model, output, fields=fields, sample_seed=seed), flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=("ppo", "sac", "both"), default="both")
    parser.add_argument("--objective", choices=(*ENV_IDS, "all"), default="variance-drop")
    parser.add_argument("--steps", type=int, nargs="+", default=[1_050_624], metavar="N",
                        help="increasing training budgets measured from the start of this run")
    parser.add_argument("--arch", type=int, nargs="+", default=HIDDEN_LAYERS, metavar="WIDTH",
                        help="MLP hidden layer widths")
    parser.add_argument("--grid-size", type=int, default=32, help="dye grid resolution along each axis")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, help="save each checkpoint with its metadata and episode history")
    parser.add_argument("--evaluate-checkpoints", action="store_true",
                        help="measure deterministic and sampled rollouts after each saved budget")
    parser.add_argument("--no-video", action="store_true", help="skip recording sampled MP4 rollouts")
    parser.add_argument("--warm-start", type=Path, help="resume PPO from a model.zip with its run.json")
    parser.add_argument("--learning-rate", type=float, help="PPO learning rate at the start of the run")
    parser.add_argument("--final-learning-rate", type=float, help="linearly decay PPO's learning rate to this value")
    parser.add_argument("--target-kl", type=float, help="stop PPO's update epochs early when KL grows too large")
    parser.add_argument("--epochs", type=int, help="maximum PPO update epochs per rollout")
    args = parser.parse_args()
    if args.grid_size <= 0:
        parser.error("--grid-size must be positive")
    if args.evaluate_checkpoints and args.run_dir is None:
        parser.error("--evaluate-checkpoints requires --run-dir")
    ppo_options = {key: value for key, value in dict(learning_rate=args.learning_rate, target_kl=args.target_kl,
                                                    n_epochs=args.epochs).items() if value is not None}
    if any(not math.isfinite(value) or value <= 0 for value in ppo_options.values()):
        parser.error("PPO learning rate, target KL and epochs must be positive")
    if (args.warm_start or ppo_options or args.final_learning_rate is not None) and args.algo != "ppo":
        parser.error("Warm starts and custom PPO settings require --algo ppo")
    if args.warm_start and (args.objective == "all" or args.run_dir is None):
        parser.error("--warm-start requires one objective and an explicit --run-dir")
    fields = comparison_fields(args.grid_size)
    for algorithm in (("ppo", "sac") if args.algo == "both" else (args.algo,)):
        for objective in (ENV_IDS if args.objective == "all" else (args.objective,)):
            print(f"Training {algorithm.upper()} on {objective}", flush=True)
            train(algorithm, fields, args.steps, args.seed, objective, run_dir=args.run_dir, video=not args.no_video,
                  hidden_layers=args.arch, evaluate_checkpoints=args.evaluate_checkpoints,
                  warm_start=args.warm_start, ppo_options=ppo_options, final_learning_rate=args.final_learning_rate)


if __name__ == "__main__":
    main()
