"""
Train PPO on the shear-mixing task and compare it with the baselines on a fixed test set.

    python train_ppo.py                                  # default settings
    python train_ppo.py --iterations 300 --seed 1 --out runs/seed1

Writes to --out:
    model.npz            trained agent (load with ppo.PPOAgent.load)
    history.csv          one line per iteration (training return, entropy, KL, ...)
    evaluation.json      returns of PPO and of every baseline on the test set
    learning_curve.png   training return over the iterations, with the baselines for reference
    mixing.png           mix-norm Phi(theta_k) / Phi(theta_0) along the episode for each strategy
"""
import argparse
import csv
import json
import os
from dataclasses import asdict

import numpy as np

from ppo import PPOAgent, PPOConfig, evaluate, train

COLORS = {'PPO': '#257de0', 'instantaneous optimum psi': '#f47230', 'random phase': '#00b894',
          'alternating, phase 0': '#f2a600', 'single shear': '#9c9c9c', 'greedy lookahead': '#191919'}


def compare(agent: PPOAgent, cfg: PPOConfig, n_test: int = 100, first_seed: int = 10_000) -> dict:
    """Returns and mix-norm ratios of PPO and of the baselines on the same n_test initial dye fields."""
    seeds = list(range(first_seed, first_seed + n_test))
    ek = dict(cfg.env_kwargs)
    absolute = {**ek, 'canonical': False}
    rng = np.random.default_rng(0)
    zeros = lambda obs, env: np.zeros(env.num_envs, dtype=np.int64)
    runs = {
        'PPO': (lambda obs, env: agent.act(obs, deterministic=True), ek),
        'instantaneous optimum psi': (zeros, ek) if ek.get('canonical') else None,
        'random phase': (lambda obs, env: rng.integers(env.single_action_space.n, size=env.num_envs), absolute),
        'alternating, phase 0': (zeros, absolute),
        'single shear': (zeros, {**absolute, 'alternate': False}),
        'greedy lookahead': (lambda obs, env: env.lookahead().argmax(axis=1), ek),
    }
    results = {}
    for name, run in runs.items():
        if run is not None:
            returns, ratios = evaluate(run[0], seeds, run[1])
            results[name] = {'returns': returns, 'ratios': ratios}
    return results


def summary_table(results: dict) -> str:
    lines = [f'{"strategy":28s} {"return":>15s}   {"final mix-norm ratio (geometric mean)":>38s}']
    for name, r in results.items():
        R = r['returns']
        geo = np.exp(np.mean(np.log(r['ratios'][-1])))
        lines.append(f'{name:28s} {R.mean():7.2f} ± {R.std():4.2f}   {geo:38.2e}')
    return '\n'.join(lines)


def plot_learning_curve(history: list, results: dict, path: str = None):
    import matplotlib.pyplot as plt
    it = np.array([h['iteration'] for h in history])
    mean = np.array([h['return_mean'] for h in history])
    std = np.array([h['return_std'] for h in history])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.fill_between(it, mean - std, mean + std, color=COLORS['PPO'], alpha=0.15, lw=0)
    ax.plot(it, mean, color=COLORS['PPO'], lw=1.6)
    ax.annotate('PPO (training episodes)', (it[-1], mean[-1]), xytext=(6, 0), textcoords='offset points',
                va='center', fontsize=8.5, color='#191919')
    for name, r in results.items():
        if name != 'PPO':
            y = r['returns'].mean()
            ax.hlines(y, it[0], it[-1], color=COLORS.get(name, '#666666'), lw=1.0, ls='--')
            ax.annotate(name, (it[-1], y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8.5, color='#191919')
    ax.set_xlim(0, it[-1] * 1.3)
    ax.set_xlabel('iteration'); ax.set_ylabel(r'return $=\log(\Phi(\theta_0)/\Phi(\theta_K))$')
    ax.set_title('PPO training (dashed: baselines on the test set)', fontsize=10, loc='left')
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def plot_mixing(results: dict, path: str = None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, r in results.items():
        geo = np.exp(np.mean(np.log(r['ratios']), axis=1))
        ax.semilogy(range(len(geo)), geo, color=COLORS.get(name, '#666666'), lw=1.6 if name == 'PPO' else 1.2,
                    marker='o' if name == 'PPO' else None, ms=4, mec='white', label=name)
        ax.annotate(name, (len(geo) - 1, geo[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8.5, color='#191919')
    ax.set_xlim(0, (len(geo) - 1) * 1.35)
    ax.set_xlabel(r'step $k$'); ax.set_title(r'$\Phi(\theta_k)/\Phi(\theta_0)$ on the test set (geometric mean)', fontsize=10, loc='left')
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--iterations', type=int, default=PPOConfig.iterations)
    ap.add_argument('--num-envs', type=int, default=PPOConfig.num_envs)
    ap.add_argument('--learning-rate', type=float, default=PPOConfig.learning_rate)
    ap.add_argument('--gae-lambda', type=float, default=PPOConfig.gae_lambda)
    ap.add_argument('--ent-coef', type=float, default=PPOConfig.ent_coef)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--out', default='runs/ppo')
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    os.makedirs(args.out, exist_ok=True)
    cfg = PPOConfig(iterations=args.iterations, num_envs=args.num_envs, learning_rate=args.learning_rate,
                    gae_lambda=args.gae_lambda, ent_coef=args.ent_coef, seed=args.seed)
    print('config:', json.dumps(asdict(cfg)))
    agent, history = train(cfg)
    agent.save(os.path.join(args.out, 'model.npz'), cfg)
    with open(os.path.join(args.out, 'history.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    results = compare(agent, cfg, args.n_test)
    print('\n' + summary_table(results))
    with open(os.path.join(args.out, 'evaluation.json'), 'w') as f:
        json.dump({name: {'return_mean': float(r['returns'].mean()), 'return_std': float(r['returns'].std()),
                          'returns': r['returns'].tolist()} for name, r in results.items()}, f, indent=1)
    plot_learning_curve(history, results, os.path.join(args.out, 'learning_curve.png'))
    plot_mixing(results, os.path.join(args.out, 'mixing.png'))
    print(f'\nsaved to {args.out}/')


if __name__ == '__main__':
    main()
