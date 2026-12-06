"""Record a trained torus-mixing PPO or SAC policy on a grid of initial dye fields.

Run `python visualization.py --help` for CLI options. From a training script,
call `save_rollout_video(model, "rollouts/comparison.mp4")` after learning.
SB3's VecVideoRecorder encodes the tiled RGB frames with MoviePy.
"""

import argparse
import json
from contextlib import closing
from functools import partial
from math import isqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder

from initial_conditions import comparison_fields
from torus_mixing_env import ENV_ID, HORIZON, TorusMixingEnv, with_time


def save_rollout_video(model, output, *, fields=None, max_steps=None, sample_seed=None,
                       fps=TorusMixingEnv.metadata["render_fps"]):
    """Record a grid of RGB renders. Supply sample_seed to draw reproducible policy actions."""
    if fps <= 0 or (max_steps is not None and max_steps <= 0):
        raise ValueError("fps and max_steps must be positive")
    output = Path(output)
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an output filename ending in .mp4")
    shape = model.observation_space.shape
    timed = len(shape) == 1 and shape[0] > 1
    n = isqrt(shape[0] - 1) if timed else shape[0]
    if shape != ((n*n + 1,) if timed else (n, n)):
        raise ValueError(f"Expected a square dye grid with optional time remaining, got {shape}")
    if fields is None:
        fields = comparison_fields(n)
        if model.n_envs in (4, 8):
            fields = dict(list(fields.items())[:model.n_envs])
    steps = HORIZON if max_steps is None else min(max_steps, HORIZON)
    peak = max(float(dye.values.numpy("x,y").max()) for dye in fields.values())
    # The recording loop stops at the episode horizon. Let render() see the last
    # dye field before SB3 would normally auto-reset at the time limit.
    envs = DummyVecEnv([
        partial(gym.make, ENV_ID, dye0=dye, render_mode="rgb_array", render_peak=peak,
                max_episode_steps=-1)
        for dye in fields.values()
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, torch.random.fork_rng(
        devices=[model.device] if model.device.type == "cuda" else [], enabled=sample_seed is not None
    ):
        if sample_seed is not None:
            torch.manual_seed(sample_seed)
            envs.seed(sample_seed)
        with closing(VecVideoRecorder(envs, tmp, lambda step: step == 0, video_length=steps)) as recorder:
            recorder.frames_per_sec = fps
            observations = recorder.reset()
            for step in range(steps):
                state = with_time(observations, step) if timed else observations
                actions, _ = model.predict(state, deterministic=sample_seed is None)
                observations, _, dones, _ = recorder.step(actions)
                if dones.any():
                    break
        Path(recorder.video_path).replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=Path("ppo_4envs.zip"),
                        help="saved SB3 checkpoint (default: ppo_4envs.zip)")
    parser.add_argument("--algo", choices=("ppo", "sac"), help="defaults to run metadata or the checkpoint filename prefix")
    parser.add_argument("--output", type=Path, help="MP4 path (default: rollouts/<model>.mp4)")
    parser.add_argument("--steps", type=int, help="cap rollout steps (default: one full episode)")
    parser.add_argument("--sample-seed", type=int, help="sample policy actions with this seed")
    parser.add_argument("--fps", type=int, default=TorusMixingEnv.metadata["render_fps"],
                        help="video frames per second (default: %(default)s)")
    args = parser.parse_args()
    metadata = args.model.with_name("run.json")
    run_checkpoint = args.model.name == "model.zip" and metadata.is_file()
    name = args.model.parent.name if run_checkpoint else args.model.stem
    algorithm = args.algo or (json.loads(metadata.read_text())["algorithm"] if run_checkpoint
                              else name.split("_")[0].lower())
    model = (SAC if algorithm == "sac" else PPO).load(args.model, device="cpu")
    suffix = "" if args.sample_seed is None else f"_sampled_seed{args.sample_seed}"
    output = args.output or Path("rollouts") / f"{name}{suffix}.mp4"
    print(save_rollout_video(model, output, max_steps=args.steps, fps=args.fps, sample_seed=args.sample_seed))


if __name__ == "__main__":
    main()
