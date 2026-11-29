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

__all__ = ['beam_search', 'beam_search_many']


def beam_search(seed: int, width: int = 64, env_kwargs: Optional[dict] = None):
    """Beam search for one initial field (smooth_noise seed). Returns (best return, best action sequence)."""
    env = ShearMixingVecEnv(1, **(env_kwargs or {}))
    env.reset(options={'seeds': [seed]})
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
