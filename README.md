# Mixing a passive scalar on the torus with alternating shear flows (PhiFlow)

A small, verified solver for the advection–diffusion equation on the flat torus
$\mathbb T^2=[0,1)^2$,

$$\partial_t\theta+u\cdot\nabla\theta=\kappa\Delta\theta,\qquad \nabla\cdot u=0,$$

where the velocity $u$ is a shear flow chosen by a controller (e.g. a reinforcement-learning agent)
and held fixed for a time $\tau$. The central object is the solution operator

$$S_\tau^u:\ \theta_0\longmapsto\theta(\tau),\qquad \theta_{k+1}=S_\tau^{u_k}\theta_k .$$

It is built on [PhiFlow](https://github.com/tum-pbs/PhiFlow) grids (`CenteredGrid`, `PERIODIC`, `Box`)
and PhiFlow's FFT routines.

## Method

* **Grid**: $N\times N$ cell-centred PhiFlow grid with periodic boundaries.
* **Actions**: sine shears `('x', A, phi)` → $u=(A\sin(2\pi y+\varphi),0)$ and `('y', A, phi)` → $u=(0,A\sin(2\pi x+\varphi))$, or any shear profile `('x', f)` → $u=(f(y),0)$.
* **Diffusion** $H_t=e^{t\kappa\Delta}$: exact Fourier multiplier.
* **Transport** $T_t$ along a shear $u=(f(y),0)$: exact; every row is translated by $t f(y)$, which is a phase factor in Fourier space.
* **Strang splitting**: $S_\tau^u\approx(H_{h/2}T_hH_{h/2})^{n}$ with $h=\tau/n$, error $O(h^2)$, no CFL restriction, no numerical diffusion.
* For a horizontal shear the $x$-part of $\Delta$ commutes with the transport. It is therefore applied once, exactly, and each substep needs only one pair of 1D FFTs. This makes the solver about 10× faster than the plain splitting, with identical results to $10^{-14}$.
* Everything runs in 64-bit floats (PhiFlow's default is 32-bit).

## Accuracy

$N=64$, $\kappa=10^{-3}$, $\tau=0.5$, $A=1$, ten actions with random phases. The table shows the largest relative error along the trajectory, against a converged reference (exact-in-time propagator on a $256\times256$ grid). Times were measured on a 2-core CPU.

| scheme | mix-norm $\Vert\theta\Vert_{\dot H^{-1}}$ | variance $\Vert\theta\Vert_{L^2}$ | time per action |
|---|---|---|---|
| `S`, `n_sub=16` | $4.1\times10^{-4}$ | $6.5\times10^{-4}$ | ~3–5 ms |
| `S`, `n_sub=32` (default) | $1.0\times10^{-4}$ | $1.6\times10^{-4}$ | ~4–7 ms |
| `S`, `n_sub=64` | $2.6\times10^{-5}$ | $4.1\times10^{-5}$ | ~7–9 ms |
| PhiFlow `advect.semi_lagrangian` ($dt=0.1$) | $6.9\times10^{-2}$ | $8.4\times10^{-2}$ | ~40 ms |
| PhiFlow `advect.mac_cormack` ($dt=0.1$) | $4.7\times10^{-2}$ | $6.1\times10^{-2}$ | ~85 ms |
| 4th-order finite differences + RK4 | $2.8\times10^{-3}$ | $2.8\times10^{-3}$ | ~4 s |

The two PhiFlow schemes underestimate both norms at every step, because interpolation adds numerical diffusion that looks like mixing. For sine shears of a fixed amplitude, `ExactSineShear` computes $S_\tau^u$ exactly in time (about 1–3 ms per action).

**Grid size.** $\kappa=10^{-3}$: $N=64$; $\kappa=3\times10^{-4}$: $N=128$; $\kappa=10^{-4}$: $N=256$. Use `tail_fraction(theta)` to check the resolution: below $10^{-4}$ the spatial error is negligible, and above $10^{-3}$ $N$ should be increased.

## Quick start

**Colab**: open `notebooks/S_tau_u_phiflow.ipynb` (File → Open notebook → GitHub). The notebook installs PhiFlow and writes `shear_mixing.py` itself.

**Locally**:

```bash
pip install -r requirements.txt
python -m pytest -q          # 25 tests (solver, environment, PPO, optimal control), a few seconds
```

On GitHub the tests run automatically after every push (`.github/workflows/tests.yml`; see the Actions tab).

```python
import shear_mixing as sm

theta = sm.smooth_noise(N=64, seed=0)                          # initial dye, mean 0, L2 norm 1
theta = sm.S(theta, ('x', 1.0, 0.0), tau=0.5, kappa=1e-3)      # one action: horizontal shear
theta = sm.S(theta, ('y', 1.0, 2.0), tau=0.5, kappa=1e-3)      # next action: vertical shear, phase 2
print(float(sm.mix_norm(theta)))

# a whole episode with a baseline policy (random sine flow)
thetas, actions = sm.rollout(sm.alternating(A=1.0, random_phase=True), sm.smooth_noise(N=64),
                             n_steps=20, tau=0.5, kappa=1e-3)
```

A policy is any function `policy(theta, k, rng) -> action`, so an RL agent plugs in the same way.
Batch dimensions are supported: one call of `S` can advance many environments at once (see the notebook).

## Gymnasium environment

`shear_mixing_env.py` wraps the solver as a [Gymnasium](https://gymnasium.farama.org) environment, the standard
interface between reinforcement-learning agents and the systems they control. One step is one action,
$\theta_{k+1}=S_\tau^{u_k}\theta_k$. It passes Gymnasium's API checker (`gymnasium.utils.env_checker.check_env`).

| | default (all configurable) |
|---|---|
| action | phase of the next sine shear, 8 values; direction alternates x, y, … (`Discrete(8)`); continuous phase and free direction are options |
| observation | low Fourier modes $\lvert p\rvert,\lvert q\rvert\le4$ of $\theta/\Vert\theta-\bar\theta\Vert_{L^2}$, time fraction, next direction (82 numbers); a block-averaged field is an option |
| reward | $\log\Vert\theta_k\Vert_{\dot H^{-1}}-\log\Vert\theta_{k+1}\Vert_{\dot H^{-1}}$; the return is the number of e-folds the mix-norm drops |
| episode | 20 actions of length $\tau=0.5$, random smooth initial dye |

```python
import gymnasium as gym
import numpy as np
import shear_mixing_env                       # registers 'ShearMixing-v0'

env = gym.make('ShearMixing-v0')              # e.g. gym.make('ShearMixing-v0', n_phases=None) for continuous phases
obs, info = env.reset(seed=0)                 # random smooth initial dye
# or start from your own initial value, written as a function of (x, y) on [0, 1)^2:
# obs, info = env.reset(options={'theta0': lambda x, y: np.sin(2 * np.pi * x)})
done = False
while not done:
    action = env.action_space.sample()        # replace with your agent
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

Baselines (default task, 10 episodes): the return is $\log(\Vert\theta_0\Vert_{\dot H^{-1}}/\Vert\theta_{20}\Vert_{\dot H^{-1}})$.

| strategy | return |
|---|---|
| single shear | 1.3 ± 0.6 |
| alternating shears, phase 0 (sine flow) | 3.4 ± 0.5 |
| alternating shears, random phase | 6.7 ± 0.5 |
| greedy one-step lookahead (uses the simulator) | 9.6 ± 0.3 |

`notebooks/gym_env_demo.ipynb` explains the interface, runs the checker and the baselines, lists all options,
and contains a template for plugging in an RL algorithm.

## Reinforcement learning with PPO

The control problem is to choose $K=20$ shears to minimise $\Phi(\theta_K)=\Vert\theta_K\Vert_{\dot H^{-1}}$.
The reward telescopes, so with $\gamma=1$ maximising the expected return minimises $\mathbb E[\log\Phi(\theta_K)]$.

```bash
python train_ppo.py --out runs/seed0          # about 8 minutes on a 2-core CPU
```

This trains PPO and evaluates it and all baselines on 100 test fields. It writes the model, the training log,
the evaluation and two figures to `runs/seed0/`. `notebooks/ppo_training.ipynb` does the same in Colab and also
compares with approximately optimal solutions and with classical initial values from the literature.

**Implementation.** `ppo.py` is PPO (Schulman et al. 2017) in plain NumPy, with the backpropagation written out
and checked against finite differences: clipped surrogate objective, GAE ($\lambda=0.5$), separate value network,
entropy bonus, Adam, gradient clipping, observation normalisation, two tanh layers of 128 units.
`ShearMixingVecEnv` advances the 64 episodes of an iteration with one batched computation per step.

**Symmetry reduction (`canonical=True`).** The task is equivariant under translations of the torus.
With the raw Fourier coefficients as observation, PPO did not improve on random phases within 40 iterations,
and supervised imitation of the greedy strategy reached only chance accuracy (13% for 8 actions).
For the shear $(A\sin(2\pi y+\varphi),0)$ the instantaneous decay rate of the squared mix-norm is
$\propto\mathrm{Re}(e^{i\varphi}Z(\theta))$ with
$Z=\sum_{p,q}p\,\overline{c_{p,q}}\,c_{p,q-1}(\lvert k_{p,q}\rvert^{-2}-\lvert k_{p,q-1}\rvert^{-2})$,
so $\psi=-\arg Z$ is the instantaneously optimal phase. In the canonical variant:
* the action is the phase relative to $\psi$;
* the observation is taken after rotating the field (next shear horizontal) and translating it ($\arg Z=\arg X=0$).

Observations and rewards are then exactly invariant under translations of the initial dye (tested), and the
imitation accuracy rises to 45%. The optimal policy is equivariant, so nothing is lost.
For fields with a symmetry, such as $\sin 2\pi x$, $Z$ or $X$ can vanish; their argument is then set to 0, so
that the results do not depend on rounding errors (tested).

**Results** (default settings, seed 0, 600 iterations = 38,400 training episodes; test set of 100 initial fields not used in training):

| strategy | return $\log(\Phi(\theta_0)/\Phi(\theta_{20}))$ | final ratio $\Phi(\theta_{20})/\Phi(\theta_0)$ |
|---|---|---|
| **PPO** (deterministic policy) | **9.05 ± 0.32** | $1.2\times10^{-4}$ |
| instantaneous optimum $\psi$ (action 0) | 7.31 ± 0.45 | $6.7\times10^{-4}$ |
| random phase (random sine flow) | 6.58 ± 0.43 | $1.4\times10^{-3}$ |
| alternating shears, phase 0 (sine flow) | 3.12 ± 0.40 | $4.4\times10^{-2}$ |
| single shear | 1.38 ± 0.50 | $2.5\times10^{-1}$ |
| greedy one-step lookahead (uses the simulator) | 9.63 ± 0.31 | $6.6\times10^{-5}$ |
| beam search, width 64 (approximate optimum; first 20 test fields only) | 10.67 ± 0.21 | $2.3\times10^{-5}$ |

`optimal.py` computes approximately optimal action sequences by beam search: it keeps the 64 best partial
sequences after every step, so it tries 512 sequences per step (width 1 is exactly the greedy lookahead, tested).
On the same 20 fields PPO reaches 8.96 and the greedy lookahead 9.59, so PPO closes 58% of the gap between random
phases and the beam-search solution, and the greedy lookahead 73%. Unlike both, PPO does not query the simulator
when it acts; one decision costs one small forward pass.

### Your own initial values

An initial value can be given as a function of $(x,y)$ on $[0,1)^2$, which is sampled at the grid points, or as
an array of grid values; this works in both environments, in `evaluate`, `beam_search` and `exhaustive_search`:

```python
import numpy as np
from ppo import PPOAgent, evaluate
from optimal import beam_search, exhaustive_search

ek = {'solver': 'exact', 'canonical': True}
agent = PPOAgent.load('runs/seed0/model.npz')
f = lambda x, y: np.sin(2 * np.pi * x)

returns, ratios = evaluate(lambda obs, env: agent.act(obs), env_kwargs=ek, theta0=[f])
best, actions = beam_search(width=64, env_kwargs=ek, theta0=f)
exact, actions = exhaustive_search(env_kwargs={**ek, 'max_steps': 6}, theta0=f)   # all 8^6 sequences, ~2 min
```

**Initial values from the literature**, with the trained policy (not retrained). Flows, horizon and norm are ours,
so the numbers are comparable with our baselines but not with the numbers in these papers. Jumps are smoothed
over a width of 0.03 (two grid cells; diffusion creates this width within the first step).
$\sin 2\pi x$ is the benchmark of Lin, Thiffeault & Doering (2011), $\sin 2\pi y$ that of Mathew et al. (2007)
and Konishi et al. (2022); two halves and the envelope ($\pm1$ on the four triangles cut out by the diagonals)
are the initial configurations of Gubanov & Cortelezzi (2010), and two halves is also that of Bressan's
conjecture and of Cheng et al. (2023). In our setting $\sin 2\pi y$ is not moved by the first (horizontal) shear.

| return, $K=20$ | $\sin 2\pi x$ | $\sin 2\pi y$ | two halves | envelope | a drop (radius 0.2) |
|---|---|---|---|---|---|
| **PPO** | **9.69** | **9.32** | **9.57** | **9.00** | **8.98** |
| instantaneous optimum $\psi$ | 4.55 | 4.42 | 4.60 | 7.16 | 6.50 |
| random phase (mean of 100) | 6.86 | 6.65 | 6.97 | 6.76 | 6.74 |
| greedy lookahead | 10.19 | 9.68 | 11.09 | 9.47 | 9.46 |
| beam search, width 64 | 10.21 | 9.68 | 11.09 | 10.17 | 10.70 |

**The exact optimum for a short horizon.** For $K=20$ the $8^{20}\approx10^{18}$ sequences cannot all be tried,
but for $K=6$ the $8^6=262{,}144$ sequences can (`exhaustive_search`). Beam search finds the exact optimum for all
five initial values; the greedy lookahead misses it for the drop:

| return, $K=6$ | $\sin 2\pi x$ | $\sin 2\pi y$ | two halves | envelope | a drop |
|---|---|---|---|---|---|
| exact optimum | 3.1817 | 2.7621 | 3.2878 | 2.9937 | 3.0965 |
| beam search, width 64 | 3.1817 | 2.7621 | 3.2878 | 2.9937 | 3.0965 |
| greedy lookahead | 3.1817 | 2.7621 | 3.2878 | 2.9937 | 2.8825 |

The PPO policy above was trained for $K=20$ and is not part of this comparison; a policy for $K=6$ is trained with
`train(PPOConfig(env_kwargs={**ek, 'max_steps': 6}))`.

## Files

| file | content |
|---|---|
| `shear_mixing.py` | the solver: `S`, `heat`, `transport`, `ExactSineShear`, norms, initial data, baseline policies, `rollout` |
| `shear_mixing_env.py` | the Gymnasium environment `ShearMixingEnv` (registered as `ShearMixing-v0`) and the batched `ShearMixingVecEnv` |
| `ppo.py` | PPO in NumPy: networks with hand-written gradients, Adam, GAE, training loop, evaluation |
| `train_ppo.py` | command-line training and evaluation (model, log, evaluation table, figures) |
| `optimal.py` | approximately optimal action sequences by beam search; the exact optimum for short horizons by exhaustive search |
| `test_shear_mixing.py` | solver tests: exact transport on the periodic torus, exact diffusion, conservation laws, agreement with plain Strang splitting, second-order convergence, divergence-free velocity, batching |
| `test_shear_mixing_env.py` | environment tests: Gymnasium API checker for all configurations, agreement with the solver, vector vs single environment, translation invariance of the canonical frame, seeding, episode length, lookahead, rendering |
| `test_ppo.py` | PPO gradients against finite differences, GAE, save/load, a short training run, beam search width 1 = greedy, exhaustive search = exact optimum, initial values given as functions or arrays, reproducible results for symmetric initial values |
| `notebooks/S_tau_u_phiflow.ipynb` | solver walkthrough with all verifications, the comparison with PhiFlow's built-in schemes, and the baseline mixing experiments (outputs included) |
| `notebooks/gym_env_demo.ipynb` | the Gymnasium environment: interface, checks, an episode, baselines, options, RL template (outputs included) |
| `notebooks/ppo_training.ipynb` | PPO training, evaluation against all baselines and against beam search, what the policy learned, classical initial values from the literature, the exact optimum for a short horizon (outputs included) |
| `requirements.txt` | pinned versions used for testing |
| `.github/workflows/tests.yml` | runs the tests on GitHub after every push |

## Notes on PhiFlow 3.4.0

* `diffuse.fourier` computes frequencies as if the grid spacing were 1. On `Box(x=1, y=1)` it therefore diffuses $N^2$ times too little; `shear_mixing.heat` uses the correct spacing.
* `advect.differential` does not accept scalar fields. The 6th-order compact finite differences (`implicit=Solve(...)`) raise an internal error together with phiml 1.16.1.
* `plot` splits dictionary labels at commas.
* Only the NumPy backend has been tested.

## References

* P. Holl, N. Thuerey, *ΦFlow (PhiFlow): Differentiable Simulations for PyTorch, TensorFlow and Jax*, ICML 2024.
* R. T. Pierrehumbert, *Tracer microstructure in the large-eddy dominated regime*, Chaos, Solitons & Fractals 4(6), 1091–1110 (1994): the random sine flow.
* A. Blumenthal, M. Coti Zelati, R. S. Gvalani, *Exponential mixing for random dynamical systems and an example of Pierrehumbert*, Ann. Probab. 51(4), 1559–1601 (2023): exponential mixing of the random sine flow.
* J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, *Proximal Policy Optimization Algorithms*, arXiv:1707.06347 (2017).
* J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016: GAE.

Classical initial values and related work on optimal mixing:

* Z. Lin, J.-L. Thiffeault, C. R. Doering, *Optimal stirring strategies for passive scalar mixing*, J. Fluid Mech. 675, 465–476 (2011): local-in-time optimal stirring, benchmark $\theta_0=\sin x$.
* G. Mathew, I. Mezić, S. Grivopoulos, U. Vaidya, L. Petzold, *Optimal control of mixing in Stokes fluid flows*, J. Fluid Mech. 580, 261–281 (2007).
* M. Konishi, M. Inubushi, S. Goto, *Fluid mixing optimization with reinforcement learning*, Sci. Rep. 12 (2022), doi:10.1038/s41598-022-18037-7: reinforcement learning for the setting of Mathew et al., $\theta_0=\sin 2\pi y$.
* L. Cortelezzi, A. Adrover, M. Giona, *Feasibility, efficiency and transportability of short-horizon optimal mixing protocols*, J. Fluid Mech. 597, 199–231 (2008): optimised protocols for the sine flow.
* O. Gubanov, L. Cortelezzi, *Towards the design of an optimal mixer*, J. Fluid Mech. 651, 27–53 (2010): optimised phases of the sine flow; initial values "vertical" (two halves) and "envelope".
* L.-T. Cheng, F. Rajasekaran, K. Y. J. Wong, A. Zlatoš, *Numerical evidence of exponential mixing by alternating shear flows* (2023): alternating shears with fixed or random shifts, initial value two halves.
* A. Bressan, *A lemma and a conjecture on the cost of rearrangements*, Rend. Sem. Mat. Univ. Padova 110, 97–102 (2003): the mixing conjecture for two halves.
