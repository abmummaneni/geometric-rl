"""Tests for ppo.py and optimal.py.

Run with   python -m pytest -q   (or simply   python test_ppo.py).
"""
import os
import tempfile

import numpy as np

from optimal import beam_search
from ppo import PPOAgent, PPOConfig, evaluate, gae, log_softmax, ppo_gradients, train

ENV = {'solver': 'exact', 'canonical': True}


def test_gradients_match_finite_differences():
    """Hand-written backpropagation of the PPO loss against central finite differences,
    with more than half of the samples clipped."""
    cfg = PPOConfig()
    rng = np.random.default_rng(0)
    B, d, n_actions = 40, 10, 5
    agent = PPOAgent(d, n_actions, (16, 16), seed=0)
    x, a = rng.standard_normal((B, d)), rng.integers(n_actions, size=B)
    logp_old = log_softmax(agent.actor.forward(x))[np.arange(B), a] + rng.uniform(-0.6, 0.6, B)
    adv, ret = rng.standard_normal(B), rng.standard_normal(B)

    def loss():
        lp = log_softmax(agent.actor.forward(x))
        p = np.exp(lp)
        rho = np.exp(lp[np.arange(B), a] - logp_old)
        surrogate = np.minimum(rho * adv, np.clip(rho, 1 - cfg.clip_coef, 1 + cfg.clip_coef) * adv)
        v = agent.critic.forward(x)[:, 0]
        return -surrogate.mean() + cfg.ent_coef * (p * lp).sum(1).mean() + cfg.vf_coef * 0.5 * np.mean((v - ret) ** 2)

    g_actor, g_critic, stats = ppo_gradients(agent, x, a, logp_old, adv, ret, cfg)
    assert stats['clipfrac'] > 0.3
    for params, grads in [(agent.actor.params, g_actor), (agent.critic.params, g_critic)]:
        for p, g in zip(params, grads):
            for _ in range(5):
                i = tuple(rng.integers(s) for s in p.shape)
                old, h = p[i], 1e-6
                p[i] = old + h; up = loss()
                p[i] = old - h; down = loss()
                p[i] = old
                fd = (up - down) / (2 * h)
                assert abs(fd - g[i]) <= 1e-5 * max(1e-3, abs(fd) + abs(g[i]))


def test_gae_with_lambda_one_is_reward_to_go_minus_value():
    rng = np.random.default_rng(1)
    R, V = rng.standard_normal((20, 3)), rng.standard_normal((20, 3))
    adv, ret = gae(R, V, 1.0, 1.0)
    assert np.allclose(adv, R[::-1].cumsum(0)[::-1] - V)
    assert np.allclose(ret, adv + V)


def test_short_training_run_and_save_load():
    agent, history = train(PPOConfig(num_envs=8, iterations=2, seed=3, env_kwargs=ENV), log_every=0)
    assert len(history) == 2 and all(np.isfinite(h['return_mean']) for h in history)
    obs = np.random.default_rng(2).standard_normal((5, agent.obs_dim))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'model.npz')
        agent.save(path, PPOConfig())
        loaded = PPOAgent.load(path)
    assert np.array_equal(agent.act(obs), loaded.act(obs))


def test_beam_search_of_width_one_is_the_greedy_lookahead():
    seeds = [10_000, 10_001]
    greedy, _ = evaluate(lambda obs, env: env.lookahead().argmax(axis=1), seeds, ENV)
    for s, g in zip(seeds, greedy):
        value, actions = beam_search(s, 1, ENV)
        assert abs(value - g) < 1e-10 and len(actions) == 20
    assert beam_search(seeds[0], 4, ENV)[0] >= greedy[0] - 1e-10


def test_given_initial_fields_match_seeded_ones():
    """theta0 = the smooth_noise fields of some seeds gives the same episodes as those seeds."""
    from shear_mixing import smooth_noise_array
    seeds = [10_000, 10_001, 10_002]
    fields = np.stack([smooth_noise_array(64, 1.0, seed=s) for s in seeds])
    greedy = lambda obs, env: env.lookahead().argmax(axis=1)
    r_seeds, ratios_seeds = evaluate(greedy, seeds, ENV)
    r_fields, ratios_fields = evaluate(greedy, env_kwargs=ENV, theta0=fields)
    assert np.allclose(r_seeds, r_fields, atol=1e-12) and np.allclose(ratios_seeds, ratios_fields, atol=1e-12)
    value, actions = beam_search(seeds[0], 2, ENV)
    value_f, actions_f = beam_search(width=2, env_kwargs=ENV, theta0=fields[0])
    assert abs(value - value_f) < 1e-12 and np.array_equal(actions, actions_f)


def test_exhaustive_search_is_the_exact_optimum():
    """For K = 3 a beam of width 8^2 keeps every prefix, so it is exhaustive too; the chunked
    enumeration (small max_batch) must give the same optimum, and nothing beats it."""
    from optimal import exhaustive_search
    env3 = {**ENV, 'max_steps': 3}
    value, actions = exhaustive_search(10_000, env3)
    value_chunked, actions_chunked = exhaustive_search(10_000, env3, max_batch=16)
    beam_value, beam_actions = beam_search(10_000, 64, env3)
    assert abs(value - beam_value) < 1e-12 and np.array_equal(actions, beam_actions)
    assert abs(value - value_chunked) < 1e-12 and np.array_equal(actions, actions_chunked)
    greedy, _ = evaluate(lambda obs, env: env.lookahead().argmax(axis=1), [10_000], env3)
    assert value >= greedy[0] - 1e-12


def test_symmetric_initial_fields_give_reproducible_results():
    """For sin 2*pi*x the reference quantities Z and X vanish by symmetry; results must not depend on
    rounding errors (tiny perturbation, scaling, added constant)."""
    f = lambda x, y: np.sin(2 * np.pi * x)
    variants = [f, lambda x, y: f(x, y) * (1 + 1e-15), lambda x, y: 3.0 * f(x, y) + 0.7]
    for policy in [lambda obs, env: np.zeros(env.num_envs, dtype=np.int64),
                   lambda obs, env: env.lookahead().argmax(axis=1)]:
        returns = [evaluate(policy, env_kwargs=ENV, theta0=v)[0][0] for v in variants]
        assert max(returns) - min(returns) < 1e-6


def test_initial_field_given_as_a_function():
    """A function f(x, y) is sampled at the cell centres and gives the same episodes as its grid values."""
    from shear_mixing import grid_values
    from shear_mixing_env import ShearMixingEnv
    f = lambda x, y: np.sin(2 * np.pi * x) + 0.5 * np.cos(2 * np.pi * (x + 2 * y))
    a = grid_values(f, 64)
    c = (np.arange(64) + 0.5) / 64
    assert abs(a[5, 7] - f(c[7], c[5])) < 1e-15
    assert np.array_equal(grid_values(lambda x, y: np.sin(2 * np.pi * x), 64)[3], np.sin(2 * np.pi * c))
    psi = lambda obs, env: np.zeros(env.num_envs, dtype=np.int64)
    r_f, ratios_f = evaluate(psi, env_kwargs=ENV, theta0=f)
    r_a, ratios_a = evaluate(psi, env_kwargs=ENV, theta0=a[None])
    assert np.allclose(r_f, r_a, atol=1e-12) and np.allclose(ratios_f, ratios_a, atol=1e-12)
    env = ShearMixingEnv(**ENV)
    obs_f, _ = env.reset(options={'theta0': f})
    obs_a, _ = env.reset(options={'theta0': a})
    assert np.array_equal(obs_f, obs_a)
    assert abs(beam_search(width=2, env_kwargs=ENV, theta0=f)[0] - beam_search(width=2, env_kwargs=ENV, theta0=a)[0]) < 1e-12


if __name__ == '__main__':
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith('test_') and callable(f)]
    for name, f in tests:
        f()
        print(f'PASS  {name}')
    print(f'all {len(tests)} tests passed')
