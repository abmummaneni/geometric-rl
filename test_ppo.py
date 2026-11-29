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


if __name__ == '__main__':
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith('test_') and callable(f)]
    for name, f in tests:
        f()
        print(f'PASS  {name}')
    print(f'all {len(tests)} tests passed')
