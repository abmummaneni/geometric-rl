"""Tests for the Gymnasium environment in shear_mixing_env.py.

Run with   python -m pytest -q   (or simply   python test_shear_mixing_env.py).
"""
import warnings

import numpy as np
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import shear_mixing as sm
import shear_mixing_env  # noqa: F401  (registers 'ShearMixing-v0')

CONFIGS = [dict(), dict(n_phases=None), dict(alternate=False), dict(n_phases=None, alternate=False),
           dict(obs_type='field'), dict(solver='exact'), dict(reward_norm=0.0), dict(render_mode='rgb_array')]


def test_gymnasium_api_checker_passes_for_all_configurations():
    for cfg in CONFIGS:
        env = gym.make('ShearMixing-v0', **cfg)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            check_env(env.unwrapped)
        problems = [str(w.message) for w in caught if not issubclass(w.category, DeprecationWarning)]
        assert not problems, (cfg, problems)


def test_environment_matches_the_solver_and_rewards_telescope():
    env = gym.make('ShearMixing-v0').unwrapped
    theta0 = sm.smooth_noise(64, seed=5)
    env.reset(seed=0, options={'theta0': theta0})
    actions, rewards = [3, 1, 7, 0, 5, 2], []
    for a in actions:
        rewards.append(env.step(a)[1])
    theta = theta0
    for k, a in enumerate(actions):                      # directions alternate x, y, ...; phase = 2 pi a / 8
        theta = sm.S(theta, ('xy'[k % 2], 1.0, 2 * np.pi * a / 8), 0.5, 1e-3, 32)
    assert np.abs(sm.to_numpy(env.theta) - sm.to_numpy(theta)).max() < 1e-12
    assert abs(sum(rewards) - np.log(float(sm.mix_norm(theta0)) / float(sm.mix_norm(theta)))) < 1e-10


def test_seeding_is_deterministic():
    env = gym.make('ShearMixing-v0')
    out = []
    for _ in range(2):
        obs, _ = env.reset(seed=42)
        rewards = [env.step(a)[1] for a in [0, 4, 2]]
        out.append((obs, rewards))
    assert np.array_equal(out[0][0], out[1][0]) and out[0][1] == out[1][1]
    obs_other, _ = env.reset(seed=43)
    assert not np.array_equal(out[0][0], obs_other)


def test_episode_length_and_observation_bounds():
    env = gym.make('ShearMixing-v0', max_steps=5)
    obs, _ = env.reset(seed=0)
    for k in range(5):
        assert env.observation_space.contains(obs)
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        assert terminated == (k == 4) and not truncated
    assert info['step'] == 5


def test_lookahead_predicts_the_step_reward():
    env = gym.make('ShearMixing-v0').unwrapped
    env.reset(seed=3)
    env.step(2)
    predicted = env.lookahead()
    a = int(np.argmax(predicted))
    assert abs(env.step(a)[1] - predicted[a]) < 1e-12


def test_vector_environment_matches_single_environment():
    from shear_mixing_env import ShearMixingEnv, ShearMixingVecEnv
    for cfg in [dict(), dict(alternate=False), dict(n_phases=None), dict(canonical=True, solver='exact')]:
        venv = ShearMixingVecEnv(3, **cfg)
        vobs, _ = venv.reset(options={'seeds': [11, 22, 33]})
        actions = [venv.action_space.sample() for _ in range(5)]
        vrew = np.array([venv.step(a)[1] for a in actions])
        for i, seed in enumerate([11, 22, 33]):
            env = ShearMixingEnv(**cfg)
            obs, _ = env.reset(options={'theta0': sm.smooth_noise(64, seed=seed)})
            assert np.abs(obs - vobs[i]).max() < 1e-6
            assert np.abs(np.array([env.step(a[i])[1] for a in actions]) - vrew[:, i]).max() < 1e-12


def test_canonical_frame_removes_translations():
    """canonical=True: translating the initial dye changes neither the observations nor the rewards."""
    from shear_mixing_env import ShearMixingEnv

    def translate(a, r, s):
        n = np.fft.fftfreq(a.shape[0], d=1 / a.shape[0])
        Q, P = np.meshgrid(n, n, indexing='ij')
        return np.real(np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (P * r + Q * s))))

    a0 = sm.to_numpy(sm.smooth_noise(64, seed=7))
    runs = []
    for r, s in [(0.0, 0.0), (0.61, 0.29), (0.123, 0.877)]:
        env = ShearMixingEnv(canonical=True, solver='exact')
        obs = [env.reset(options={'theta0': translate(a0, r, s)})[0]]
        rewards = []
        for a in [3, 0, 7, 1, 5, 2]:
            o, rew, *_ = env.step(a)
            obs.append(o); rewards.append(rew)
        runs.append((np.array(obs), np.array(rewards)))
    for obs, rewards in runs[1:]:
        assert np.abs(obs - runs[0][0]).max() < 1e-5 and np.abs(rewards - runs[0][1]).max() < 1e-12


def test_action_zero_is_instantaneously_optimal_for_short_steps():
    from shear_mixing_env import ShearMixingVecEnv
    venv = ShearMixingVecEnv(16, canonical=True, solver='exact', tau=0.01)
    venv.reset(seed=5)
    assert (venv.lookahead().argmax(axis=1) == 0).all()


def test_render_rgb_array():
    env = gym.make('ShearMixing-v0', render_mode='rgb_array')
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (64, 64, 3) and frame.dtype == np.uint8


if __name__ == '__main__':
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith('test_') and callable(f)]
    for name, f in tests:
        f()
        print(f'PASS  {name}')
    print(f'all {len(tests)} tests passed')
