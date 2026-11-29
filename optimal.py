"""
optimal — approximately optimal control sequences by beam search (model-based reference for RL).

For one initial dye field theta_0 the dynamics is deterministic, so the best feedback policy and the
best open-loop action sequence give the same value
    min over (a_0, ..., a_{K-1}) of Phi(theta_K),     theta_{k+1} = S_tau^{u(a_k)} theta_k .
There are n_actions^K sequences (8^20 ~ 1e18 for the default task), so the minimum is approximated by
beam search: after every step only the `width` partial sequences with the smallest Phi(theta_k) are kept,
and each of them is extended by every action. width = 1 is the greedy one-step lookahead; increasing
the width until the value stops changing gives a good approximation of the optimum.
"""
from typing import Optional, Sequence

import numpy as np
from phi.flow import CenteredGrid, PERIODIC, math, batch, spatial

from shear_mixing_env import ShearMixingVecEnv

__all__ = ['beam_search', 'beam_search_many', 'exhaustive_search']


def beam_search(seed: Optional[int] = None, width: int = 64, env_kwargs: Optional[dict] = None, theta0=None):
    """Beam search for one initial field, given by a smooth_noise seed or directly by theta0
    (a function f(x, y) or an (N, N) array of grid values). Returns (best return, best action sequence)."""
    if (seed is None) == (theta0 is None):
        raise ValueError('give either seed or theta0')
    env = ShearMixingVecEnv(1, **(env_kwargs or {}))
    env.reset(options={'seeds': [seed]} if theta0 is None else {'theta0': theta0})
    t = env.template
    n_actions = t.action_space.n
    log_phi0 = np.log(env._norm[0])
    theta = env.theta.values.numpy('env,y,x')                    # beams: (B, N, N)
    history = np.zeros((1, 0), dtype=np.int64)
    score = np.zeros(1)
    for k in range(t.max_steps):
        B = theta.shape[0]
        ref = np.repeat(t.instant_phase(theta, k), n_actions) if t.canonical else None
        children = np.repeat(theta, n_actions, axis=0)            # every beam extended by every action
        actions = np.tile(np.arange(n_actions), B)
        dirs, phases = t.decode_actions(actions, k, ref)
        field = CenteredGrid(math.tensor(children, batch('env'), spatial('y,x')), PERIODIC, bounds=env.theta.bounds)
        new = env._advance(field, dirs, phases)
        score_children = log_phi0 - np.log(env._measure(new))   # = return so far
        keep = np.argsort(-score_children)[:width]
        theta = new.values.numpy('env,y,x')[keep]
        history = np.concatenate([np.repeat(history, n_actions, axis=0)[keep], actions[keep, None]], axis=1)
        score = score_children[keep]
    return float(score[0]), history[0]


def beam_search_many(seeds: Sequence[int], width: int = 64, env_kwargs: Optional[dict] = None) -> np.ndarray:
    """Beam-search returns for several initial fields."""
    return np.array([beam_search(s, width, env_kwargs)[0] for s in seeds])


def exhaustive_search(seed: Optional[int] = None, env_kwargs: Optional[dict] = None, theta0=None,
                      max_batch: int = 4096):
    """The exact optimum: tries all n_actions^K action sequences (only feasible for short horizons,
    e.g. max_steps=6 gives 8^6 = 262,144 sequences, a few minutes). The initial field is given by a
    smooth_noise seed or by theta0 (function f(x, y) or (N, N) array).
    The first steps are enumerated breadth-first while at most max_batch fields are kept; the
    remaining steps are enumerated for chunks of these prefixes, so that at most max_batch fields are
    held at a time. Returns (optimal return, optimal action sequence)."""
    if (seed is None) == (theta0 is None):
        raise ValueError('give either seed or theta0')
    env = ShearMixingVecEnv(1, **(env_kwargs or {}))
    env.reset(options={'seeds': [seed]} if theta0 is None else {'theta0': theta0})
    t = env.template
    n, K = t.action_space.n, t.max_steps
    log_phi0 = np.log(env._norm[0])
    bounds = env.theta.bounds

    def expand(theta, history, k):
        """All children of the fields theta (B, N, N) at step k, with their action histories."""
        B = theta.shape[0]
        ref = np.repeat(t.instant_phase(theta, k), n) if t.canonical else None
        actions = np.tile(np.arange(n), B)
        dirs, phases = t.decode_actions(actions, k, ref)
        field = CenteredGrid(math.tensor(np.repeat(theta, n, axis=0), batch('env'), spatial('y,x')), PERIODIC,
                             bounds=bounds)
        new = env._advance(field, dirs, phases).values.numpy('env,y,x')
        return new, np.concatenate([np.repeat(history, n, axis=0), actions[:, None]], axis=1)

    split = 0                                   # breadth-first part: n^split <= max_batch prefixes
    while split < K and n ** (split + 1) <= max_batch:
        split += 1
    theta, history = env.theta.values.numpy('env,y,x'), np.zeros((1, 0), dtype=np.int64)
    for k in range(split):
        theta, history = expand(theta, history, k)
    chunk = max(1, max_batch // n ** (K - split))
    best, best_seq = -np.inf, None
    for c in range(0, len(theta), chunk):
        th, h = theta[c:c + chunk], history[c:c + chunk]
        for k in range(split, K):
            th, h = expand(th, h, k)
        score = log_phi0 - np.log(t.norm_of(th))
        i = int(np.argmax(score))
        if score[i] > best:
            best, best_seq = float(score[i]), h[i]
    return best, best_seq
