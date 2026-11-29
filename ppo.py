"""
ppo — Proximal Policy Optimization (Schulman et al. 2017) in plain NumPy, for the shear-mixing task.

Everything is written out: the two networks and their gradients (backpropagation by hand), the Adam
optimiser, generalized advantage estimation (GAE) and the clipped surrogate objective. No
deep-learning library is needed, so the code runs anywhere NumPy runs.

The update. Transitions (s, a, r) are collected with the current policy pi_old. The new policy
pi_theta maximises
    L(theta) = E[ min(rho A, clip(rho, 1 - eps, 1 + eps) A) ] + c_e E[ H(pi_theta(. | s)) ],
    rho = pi_theta(a | s) / pi_old(a | s),
and the critic V_phi minimises E[(V_phi(s) - R)^2]. A are GAE advantage estimates
    delta_t = r_t + gamma V(s_{t+1}) - V(s_t),     A_t = sum_l (gamma lambda)^l delta_{t+l},
and R = A + V are the matching returns.

The task. The reward telescopes, so with gamma = 1 the return of an episode is
log(Phi(theta_0) / Phi(theta_K)) with Phi the mix-norm. Maximising the expected return therefore
minimises E[log Phi(theta_K)], the optimal control problem. The policy sees the normalised low
Fourier modes of theta_k and the time k / K, i.e. it is a feedback law pi(a | theta_k, k).
"""
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shear_mixing_env import ShearMixingVecEnv

__all__ = ['PPOConfig', 'PPOAgent', 'train', 'evaluate', 'baseline_policies', 'gae', 'ppo_gradients']


# ----------------------------------------------------------------------------- building blocks
def _orthogonal(n_in: int, n_out: int, gain: float, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((max(n_in, n_out), min(n_in, n_out)))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    return gain * (q if n_in >= n_out else q.T)


class MLP:
    """Fully connected network: tanh hidden layers, linear output layer."""

    def __init__(self, sizes: Sequence[int], out_gain: float, rng: np.random.Generator):
        self.W, self.b = [], []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            gain = out_gain if i == len(sizes) - 2 else np.sqrt(2.0)
            self.W.append(_orthogonal(n_in, n_out, gain, rng))
            self.b.append(np.zeros(n_out))

    @property
    def params(self) -> List[np.ndarray]:
        return self.W + self.b

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Output for a batch x (B, n_in); keeps the activations for backward()."""
        self._h = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self._h[-1] @ W + b
            self._h.append(np.tanh(z) if i < len(self.W) - 1 else z)
        return self._h[-1]

    def backward(self, g: np.ndarray) -> List[np.ndarray]:
        """Given dLoss/dOutput (B, n_out) for the last forward() batch, return dLoss/dparams."""
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = self._h[i].T @ g
            gb[i] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (1.0 - self._h[i] ** 2)     # tanh' = 1 - tanh^2
        return gW + gb


class Adam:
    """Adam optimiser (Kingma & Ba 2015) acting in place on a list of arrays."""

    def __init__(self, params: List[np.ndarray], lr: float = 3e-4, betas=(0.9, 0.999), eps: float = 1e-5):
        self.lr, (self.b1, self.b2), self.eps = lr, betas, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def clip_grad_norm(grads: List[np.ndarray], max_norm: float) -> Tuple[List[np.ndarray], float]:
    total = float(np.sqrt(sum(np.sum(g * g) for g in grads)))
    if total > max_norm:
        grads = [g * (max_norm / (total + 1e-12)) for g in grads]
    return grads, total


class RunningMeanStd:
    """Running mean and variance of the observations, used to normalise the network input."""

    def __init__(self, dim: int):
        self.mean, self.var, self.count = np.zeros(dim), np.ones(dim), 1e-4

    def update(self, x: np.ndarray):
        bm, bv, bc = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


# ----------------------------------------------------------------------------- PPO
@dataclass
class PPOConfig:
    num_envs: int = 64                 # environments per iteration (one episode each)
    iterations: int = 600              # each iteration = num_envs episodes of max_steps actions
    update_epochs: int = 10            # passes over each batch
    num_minibatches: int = 4
    learning_rate: float = 1e-3
    anneal_lr: bool = True             # linear decay of the learning rate to 0
    gamma: float = 1.0                 # finite horizon, objective = final mix-norm: no discounting
    gae_lambda: float = 0.5           # small lambda: less noise from later actions
    clip_coef: float = 0.2             # eps in the clipped objective
    ent_coef: float = 0.01             # entropy bonus c_e
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: Tuple[int, ...] = (128, 128)
    seed: int = 0
    env_kwargs: dict = field(default_factory=lambda: {'solver': 'exact', 'canonical': True})


class PPOAgent:
    """Categorical policy pi(a | s) = softmax(actor(s)) and value function V(s) = critic(s)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: Sequence[int] = (64, 64), seed: int = 0):
        rng = np.random.default_rng(seed)
        self.actor = MLP([obs_dim, *hidden, n_actions], 0.01, rng)
        self.critic = MLP([obs_dim, *hidden, 1], 1.0, rng)
        self.obs_rms = RunningMeanStd(obs_dim)
        self.rng = np.random.default_rng(seed + 1)
        self.obs_dim, self.n_actions, self.hidden = int(obs_dim), int(n_actions), tuple(int(h) for h in hidden)

    def act_normalized(self, x: np.ndarray, deterministic: bool = False):
        """Actions, their log-probabilities and the values for normalised observations x."""
        logp_all = log_softmax(self.actor.forward(x))
        if deterministic:
            a = logp_all.argmax(axis=1)
        else:                                                    # sample from the categorical distribution
            u = self.rng.random((len(x), 1))
            a = np.minimum((np.exp(logp_all).cumsum(axis=1) < u).sum(axis=1), self.n_actions - 1)
        value = self.critic.forward(x)[:, 0]
        return a, logp_all[np.arange(len(a)), a], value

    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Actions for raw observations (batch), e.g. for evaluation."""
        return self.act_normalized(self.obs_rms.normalize(np.asarray(obs, dtype=np.float64)), deterministic)[0]

    def save(self, path: str, config: Optional[PPOConfig] = None):
        arrays = {f'actor_{i}': p for i, p in enumerate(self.actor.params)}
        arrays.update({f'critic_{i}': p for i, p in enumerate(self.critic.params)})
        meta = {'obs_dim': self.obs_dim, 'n_actions': self.n_actions, 'hidden': list(self.hidden),
                'config': asdict(config) if config is not None else None}
        np.savez(path, obs_mean=self.obs_rms.mean, obs_var=self.obs_rms.var, obs_count=self.obs_rms.count,
                 meta=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path: str) -> 'PPOAgent':
        d = np.load(path)
        meta = json.loads(str(d['meta']))
        agent = cls(meta['obs_dim'], meta['n_actions'], meta['hidden'])
        for i, p in enumerate(agent.actor.params):
            p[...] = d[f'actor_{i}']
        for i, p in enumerate(agent.critic.params):
            p[...] = d[f'critic_{i}']
        agent.obs_rms.mean, agent.obs_rms.var, agent.obs_rms.count = d['obs_mean'], d['obs_var'], float(d['obs_count'])
        return agent


def gae(rewards: np.ndarray, values: np.ndarray, gamma: float, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """Advantages and returns for synchronised episodes that all end after step K.
    rewards, values: arrays of shape (K, num_envs); the state after the last step is terminal (V = 0)."""
    K = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last = np.zeros(rewards.shape[1])
    for t in reversed(range(K)):
        next_value = values[t + 1] if t + 1 < K else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


def ppo_gradients(agent: PPOAgent, x, a, logp_old, adv, ret, cfg: PPOConfig):
    """Gradients of the PPO loss on one minibatch, for the actor and the critic.

    Loss = -mean(min(rho A, clip(rho) A)) - c_e mean(H) + c_v mean((V - R)^2) / 2.
    With z the logits and p = softmax(z):
      d log p_a / dz = e_a - p,    dH / dz = -p (log p + H),
      d(-min(rho A, clip(rho) A)) / d log p_a = -rho A where the unclipped term is the smaller one, else 0."""
    B = len(a)
    idx = np.arange(B)
    logp_all = log_softmax(agent.actor.forward(x))
    p = np.exp(logp_all)
    rho = np.exp(logp_all[idx, a] - logp_old)
    rho_clipped = np.clip(rho, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
    surrogate = np.minimum(rho * adv, rho_clipped * adv)
    entropy = -(p * logp_all).sum(axis=1)
    active = rho * adv <= rho_clipped * adv
    g_logp = -(rho * adv * active) / B
    onehot = np.zeros_like(p)
    onehot[idx, a] = 1.0
    g_logits = g_logp[:, None] * (onehot - p) + cfg.ent_coef * p * (logp_all + entropy[:, None]) / B
    g_actor = agent.actor.backward(g_logits)

    v = agent.critic.forward(x)[:, 0]
    g_critic = agent.critic.backward((cfg.vf_coef * (v - ret) / B)[:, None])

    log_rho = np.log(rho)
    stats = {'policy_loss': float(-surrogate.mean()), 'value_loss': float(0.5 * np.mean((v - ret) ** 2)),
             'entropy': float(entropy.mean()), 'approx_kl': float(np.mean((rho - 1) - log_rho)),
             'clipfrac': float(np.mean(np.abs(rho - 1) > cfg.clip_coef))}
    return g_actor, g_critic, stats


def train(cfg: PPOConfig = PPOConfig(), log_every: int = 10, print_fn: Callable = print):
    """Train a PPO agent on the shear-mixing task. Returns (agent, history), history = one dict per iteration."""
    env = ShearMixingVecEnv(cfg.num_envs, **cfg.env_kwargs)
    obs_dim, n_actions = env.single_observation_space.shape[0], env.single_action_space.n
    K, n = env.template.max_steps, cfg.num_envs
    agent = PPOAgent(obs_dim, n_actions, cfg.hidden, cfg.seed)
    opt_actor = Adam(agent.actor.params, cfg.learning_rate)
    opt_critic = Adam(agent.critic.params, cfg.learning_rate)
    rng = np.random.default_rng(cfg.seed + 2)
    batch_size = K * n
    mb_size = batch_size // cfg.num_minibatches
    history = []
    t_start = time.time()
    for it in range(cfg.iterations):
        lr = cfg.learning_rate * (1.0 - it / cfg.iterations) if cfg.anneal_lr else cfg.learning_rate
        opt_actor.lr = opt_critic.lr = lr

        # ---- collect num_envs episodes with the current policy
        X = np.zeros((K, n, obs_dim)); A = np.zeros((K, n), dtype=np.int64)
        LP, V, R = np.zeros((K, n)), np.zeros((K, n)), np.zeros((K, n))
        obs, info = env.reset(seed=int(rng.integers(2 ** 31)))
        for t in range(K):
            agent.obs_rms.update(obs)
            X[t] = agent.obs_rms.normalize(obs)
            A[t], LP[t], V[t] = agent.act_normalized(X[t])
            obs, R[t], terminated, truncated, info = env.step(A[t])
        final_ratio = info['norm_ratio']

        # ---- advantages and PPO update
        adv, ret = gae(R, V, cfg.gamma, cfg.gae_lambda)
        xb, ab, lpb = X.reshape(batch_size, obs_dim), A.reshape(-1), LP.reshape(-1)
        advb, retb = adv.reshape(-1), ret.reshape(-1)
        stats_list = []
        for epoch in range(cfg.update_epochs):
            perm = rng.permutation(batch_size)
            for start in range(0, batch_size, mb_size):
                i = perm[start:start + mb_size]
                adv_mb = (advb[i] - advb[i].mean()) / (advb[i].std() + 1e-8)
                g_a, g_c, st = ppo_gradients(agent, xb[i], ab[i], lpb[i], adv_mb, retb[i], cfg)
                g_a, _ = clip_grad_norm(g_a, cfg.max_grad_norm)
                g_c, _ = clip_grad_norm(g_c, cfg.max_grad_norm)
                opt_actor.step(agent.actor.params, g_a)
                opt_critic.step(agent.critic.params, g_c)
                stats_list.append(st)

        returns = R.sum(axis=0)
        var_ret = np.var(retb)
        row = {'iteration': it + 1, 'episodes': (it + 1) * n, 'return_mean': float(returns.mean()),
               'return_std': float(returns.std()), 'final_ratio_geomean': float(np.exp(np.mean(np.log(final_ratio)))),
               'explained_variance': float(1 - np.var(retb - V.reshape(-1)) / var_ret) if var_ret > 0 else float('nan'),
               'learning_rate': lr, 'time': time.time() - t_start}
        row.update({k: float(np.mean([s[k] for s in stats_list])) for k in stats_list[0]})
        history.append(row)
        if log_every and (it % log_every == 0 or it == cfg.iterations - 1):
            print_fn(f"iter {it + 1:4d}  return {row['return_mean']:6.2f} ± {row['return_std']:4.2f}  "
                     f"entropy {row['entropy']:.2f}  kl {row['approx_kl']:.4f}  clipfrac {row['clipfrac']:.2f}  "
                     f"expl.var {row['explained_variance']:.2f}  [{row['time']:.0f}s]")
    return agent, history


# ----------------------------------------------------------------------------- evaluation
def evaluate(policy: Callable, seeds: Optional[Sequence[int]] = None, env_kwargs: Optional[dict] = None,
             theta0=None):
    """One episode per initial field with actions = policy(obs, env). The initial fields are given
    either by smooth_noise seeds or directly by theta0: a function f(x, y), a list of functions or
    (N, N) arrays, or an array of shape (n, N, N).
    Returns (returns (n,), norm ratios Phi(theta_k)/Phi(theta_0) of shape (K + 1, n))."""
    if (seeds is None) == (theta0 is None):
        raise ValueError('give either seeds or theta0')
    if callable(theta0):
        theta0 = [theta0]
    n = len(seeds) if theta0 is None else len(theta0)
    env = ShearMixingVecEnv(n, **(env_kwargs or {}))
    obs, info = env.reset(options={'seeds': list(seeds)} if theta0 is None else {'theta0': theta0})
    total, ratios = np.zeros(n), [info['norm_ratio']]
    for _ in range(env.template.max_steps):
        obs, r, terminated, truncated, info = env.step(policy(obs, env))
        total += r
        ratios.append(info['norm_ratio'])
    return total, np.array(ratios)


def baseline_policies(n_actions: int = 8, seed: int = 0) -> Dict[str, Callable]:
    """Reference strategies as functions (obs, env) -> actions (for environments with alternate=True)."""
    rng = np.random.default_rng(seed)
    return {'alternating, phase 0': lambda obs, env: np.zeros(env.num_envs, dtype=np.int64),
            'random phase': lambda obs, env: rng.integers(n_actions, size=env.num_envs),
            'greedy lookahead': lambda obs, env: env.lookahead().argmax(axis=1)}
