"""
shear_mixing_env — a Gymnasium environment for mixing a passive scalar on the torus with
alternating shear flows. One step of the environment is one application of S_tau^u from
`shear_mixing`:

    theta_{k+1} = S_tau^{u_k} theta_k ,      u_k = the shear flow chosen by the agent.

Default task (all of it configurable in the constructor)
--------------------------------------------------------
* action      : the phase of the next sine shear, one of `n_phases` equally spaced values
                (Discrete(n_phases)); the direction alternates x, y, x, y, ...
                With n_phases=None the phase is continuous: Box(-1, 1, (1,)) -> phi = pi (a + 1).
                With alternate=False the agent also chooses the direction.
* observation : the low Fourier modes |p|, |q| <= obs_modes of theta / ||theta - mean||_{L^2}
                (real and imaginary parts, one mode of each +-k pair), followed by the time
                fraction k / max_steps and, when directions alternate, the next direction (0 = x, 1 = y).
                obs_type='field' gives a block-averaged, normalised obs_size x obs_size field instead.
                The dynamics is linear, so the normalised field carries all the information that
                matters for the choice of the next shear.
* reward      : r_k = log ||theta_k||_s - log ||theta_{k+1}||_s, with the homogeneous Sobolev
                norm of index s = reward_norm (default -1, the mix-norm). The return of an episode
                is log(||theta_0||_s / ||theta_K||_s), i.e. how many e-folds the mix-norm dropped.
* episode     : max_steps actions; the horizon is part of the task (the time fraction is observed),
                so the last step returns terminated=True.
* start state : a random smooth dye field (`shear_mixing.smooth_noise`), drawn from the environment's
                seeded random number generator; reset(options={'theta0': theta0}) sets it explicitly,
                as a function f(x, y) (e.g. lambda x, y: np.sin(2*np.pi*x), sampled at the cell
                centres), an (N, N) array of grid values or a CenteredGrid.

Symmetry-reduced variant (canonical=True, used for training)
------------------------------------------------------------
The task is equivariant under translations of the torus: translating theta by s across the flow
shifts the best phase by -2 pi s / L. For the horizontal shear u = (A sin(2 pi y / L + phi), 0),
    d/dt ||theta||^2_{H^-1} = -c Re(e^{i phi} Z(theta)),
    Z = sum_{p,q} p conj(c_{p,q}) c_{p,q-1} (|k_{p,q}|^-2 - |k_{p,q-1}|^-2),       c = Fourier coefficients,
so psi = -arg Z is the instantaneously optimal phase. With canonical=True
* the action is the phase relative to psi:  phi = psi(theta_k) + 2 pi j / n_phases   (j = 0: instantaneous optimum);
* the observation is computed in a canonical frame: theta is rotated so that the next shear is
  horizontal and translated so that arg Z = 0 and arg X = 0 (X = sum conj(c_{p,q}) c_{p-1,q} / (|k_{p,q}| |k_{p-1,q}|)).
Observations and rewards are then invariant under all translations of the initial dye, so the
policy only has to learn the translation-invariant part of the decision.

Usage
-----
    import gymnasium as gym
    import shear_mixing_env                      # registers 'ShearMixing-v0'
    env = gym.make('ShearMixing-v0')             # keyword arguments go to ShearMixingEnv
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

    # many environments advanced by one batched PhiFlow call per step (for training)
    venv = shear_mixing_env.ShearMixingVecEnv(num_envs=64)
    obs, info = venv.reset(seed=0)               # obs has shape (64, 82)
"""
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.vector import VectorEnv, AutoresetMode
from gymnasium.vector.utils import batch_space
from phi.flow import CenteredGrid, Box, PERIODIC, math, batch, spatial

import shear_mixing as sm

__all__ = ['ShearMixingEnv', 'ShearMixingVecEnv']


_DEGENERATE = 1e-12


def _angle(z):
    """arg z, and 0 when |z| <= 1e-12. Z and X are computed from unit-norm coefficients and are of
    order 1e-4..1e-2 for a generic field; they vanish exactly for fields with a symmetry (e.g.
    sin 2*pi*x), where arg would only reflect rounding errors. The fixed choice 0 makes the
    canonical frame, and hence every result, reproducible for such fields."""
    z = np.asarray(z)
    return np.where(np.abs(z) > _DEGENERATE, np.angle(z), 0.0)


class ShearMixingEnv(gym.Env):
    """Gymnasium environment: choose shear flows to mix a dye on the torus as fast as possible."""

    metadata = {'render_modes': ['rgb_array'], 'render_fps': 4}

    def __init__(self, N: int = 64, L: float = 1.0, kappa: float = 1e-3, A: float = 1.0, tau: float = 0.5,
                 n_sub: int = 32, max_steps: int = 20, n_phases: Optional[int] = 8, alternate: bool = True,
                 obs_type: str = 'fourier', obs_modes: int = 4, obs_size: int = 16, reward_norm: float = -1.0,
                 solver: str = 'strang', init_n0: float = 3.0, canonical: bool = False,
                 render_mode: Optional[str] = None):
        super().__init__()
        if obs_type not in ('fourier', 'field'):
            raise ValueError("obs_type must be 'fourier' or 'field'")
        if canonical and not (alternate and obs_type == 'fourier'):
            raise ValueError("canonical=True needs alternate=True and obs_type='fourier'")
        if solver not in ('strang', 'exact'):
            raise ValueError("solver must be 'strang' or 'exact'")
        if obs_type == 'field' and N % obs_size != 0:
            raise ValueError('obs_size must divide N')
        if obs_type == 'fourier' and not 1 <= obs_modes < N // 2:
            raise ValueError('need 1 <= obs_modes < N/2')
        if render_mode is not None and render_mode not in self.metadata['render_modes']:
            raise ValueError(f'render_mode must be one of {self.metadata["render_modes"]}')
        self.N, self.L, self.kappa, self.A, self.tau, self.n_sub = N, L, kappa, A, tau, n_sub
        self.max_steps, self.n_phases, self.alternate = max_steps, n_phases, alternate
        self.obs_type, self.obs_modes, self.obs_size = obs_type, obs_modes, obs_size
        self.reward_norm, self.solver, self.init_n0 = reward_norm, solver, init_n0
        self.canonical, self.render_mode = canonical, render_mode
        # full Fourier grid (C[q, p]: rows = y-wavenumber q, columns = x-wavenumber p) for psi and the canonical frame
        n = np.fft.fftfreq(N, d=1 / N)
        self._Q, self._P = np.meshgrid(n, n, indexing='ij')
        k2 = (2 * np.pi / L) ** 2 * (self._P ** 2 + self._Q ** 2)
        self._inv_k2 = np.where(k2 > 0, 1 / np.where(k2 > 0, k2, 1), 0.0)
        self._inv_k = np.sqrt(self._inv_k2)
        self._phase_full = np.exp(-1j * np.pi * (self._P + self._Q) / N)
        self._ws = np.where(k2 > 0, np.where(k2 > 0, k2, 1.0) ** reward_norm, 0.0)   # weights of the reward norm
        # 'exact' is exact in time for sine shears of the fixed amplitude A (and faster)
        self._exact = sm.ExactSineShear(N, L, A, tau, kappa) if solver == 'exact' else None

        # ---- action space
        if n_phases is None:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1 if alternate else 2,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(n_phases if alternate else 2 * n_phases)

        # ---- observation space
        n_time = 2 if alternate else 1
        if obs_type == 'fourier':
            M = obs_modes
            p, q = np.meshgrid(np.arange(-M, M + 1), np.arange(-M, M + 1))
            half = (q > 0) | ((q == 0) & (p > 0))                      # one mode of each +-k pair
            self._modes_p, self._modes_q = p[half], q[half]
            # values sit at cell centres (j + 1/2) dx: phase factor turning DFT entries into Fourier coefficients
            self._phase_corr = np.exp(-1j * np.pi * (self._modes_p + self._modes_q) / N)
            n_feat, bound = 2 * len(self._modes_p), 1.0               # |coefficient| <= 1 after normalisation
        else:
            n_feat, bound = obs_size * obs_size, float(N)             # max|a| <= N * rms(a) (Cauchy-Schwarz)
        low = np.concatenate([np.full(n_feat, -bound), np.zeros(n_time)]).astype(np.float32)
        high = np.concatenate([np.full(n_feat, bound), np.ones(n_time)]).astype(np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        self.theta: Optional[CenteredGrid] = None                      # current dye field (PhiFlow)
        self.k = 0
        self._norm, self._psi, self._feats = None, None, None
        self._vmax = 1.0

    # ------------------------------------------------------------------ helpers
    def decode_actions(self, actions, k: int, ref=None):
        """Vectorised action decoding at step k: returns (directions, phases), two arrays of length B
        for a batch of B actions (directions are 'x' or 'y'). With canonical=True the phases are
        relative to `ref` (the instantaneously optimal phases psi, one per copy)."""
        if self.n_phases is None:
            a = np.clip(np.asarray(actions, dtype=np.float64).reshape(-1, self.action_space.shape[0]), -1.0, 1.0)
            phases = np.pi * (a[:, 0] + 1.0)
            dirs = np.full(len(a), 'xy'[k % 2]) if self.alternate else np.where(a[:, 1] < 0, 'x', 'y')
        else:
            a = np.asarray(actions).astype(np.int64).reshape(-1)
            if self.alternate:
                dirs, j = np.full(len(a), 'xy'[k % 2]), a
            else:
                dirs, j = np.where(a < self.n_phases, 'x', 'y'), a % self.n_phases
            phases = 2 * np.pi * j / self.n_phases
        if self.canonical:
            phases = np.mod(phases + np.asarray(ref).reshape(-1), 2 * np.pi)
        return dirs, phases

    def decode_action(self, action) -> tuple:
        """Map an action of `action_space` to a shear flow (direction, A, phase) for the current state."""
        dirs, phases = self.decode_actions([action] if self.n_phases is not None else np.asarray(action)[None],
                                           self.k, self._psi)
        return (str(dirs[0]), self.A, float(phases[0]))

    # ---- spectral analysis: one FFT gives the reward norm, the observation features and psi
    def _coeffs(self, F: np.ndarray, k: int, orient: bool) -> np.ndarray:
        """Normalised Fourier coefficients C[..., q, p] (mean removed, sum |C|^2 = 1) from the DFT F of the dye
        values; orient=True rotates the field so that the shear of step k is horizontal."""
        if orient and self.alternate and k % 2 == 1:
            F = np.swapaxes(F, -2, -1)                       # DFT of the transposed field
        C = F * (self._phase_full / (self.N * self.N))      # cell-centred samples -> Fourier coefficients
        C[..., 0, 0] = 0.0
        return C / (np.sqrt(np.sum(np.abs(C) ** 2, axis=(-2, -1), keepdims=True)) + 1e-300)

    def _Z(self, C: np.ndarray) -> np.ndarray:
        """Z = sum p conj(c_{p,q}) c_{p,q-1} (|k_{p,q}|^-2 - |k_{p,q-1}|^-2); the instantaneous change of the
        squared mix-norm under (A sin(2 pi y / L + phi), 0) is proportional to -Re(e^{i phi} Z)."""
        Cm, inv_m = np.roll(C, 1, axis=-2), np.roll(self._inv_k2, 1, axis=-2)
        return np.sum(self._P * np.conj(C) * Cm * (self._inv_k2 - inv_m), axis=(-2, -1))

    def _X(self, C: np.ndarray) -> np.ndarray:
        """X = sum conj(c_{p,q}) c_{p-1,q} / (|k_{p,q}| |k_{p-1,q}|); unchanged by translations across the flow."""
        return np.sum(np.conj(C) * np.roll(C, 1, axis=-1) * self._inv_k * np.roll(self._inv_k, 1, axis=-1), axis=(-2, -1))

    def analyze(self, a: np.ndarray, k: int):
        """For dye values a[..., y, x] at step k (any leading batch axes), from a single FFT:
        returns (observation features, instantaneously optimal phase psi or None, reward norm ||theta||_s)."""
        F = np.fft.fft2(a, axes=(-2, -1))
        norm = np.sqrt(self.L ** 2 * np.sum(np.abs(F / (self.N * self.N)) ** 2 * self._ws, axis=(-2, -1)))
        psi = None
        if self.obs_type == 'field':
            b = a - a.mean(axis=(-2, -1), keepdims=True)
            b = b / (np.sqrt(np.mean(b ** 2, axis=(-2, -1), keepdims=True)) + 1e-300)
            m = self.N // self.obs_size
            feats = b.reshape(*b.shape[:-2], self.obs_size, m, self.obs_size, m).mean(axis=(-3, -1))
            return feats.reshape(*b.shape[:-2], -1), psi, norm
        C = self._coeffs(F, k, orient=self.canonical)
        c = C[..., self._modes_q % self.N, self._modes_p % self.N]
        if self.canonical:
            arg_z = _angle(self._Z(C))
            psi = np.mod(-arg_z, 2 * np.pi)
            # canonical frame: translate so that arg Z = 0 and arg X = 0 (only the observed modes are needed)
            c = c * np.exp(1j * (self._modes_q * arg_z[..., None] + self._modes_p * _angle(self._X(C))[..., None]))
        return np.concatenate([c.real, c.imag], axis=-1), psi, norm

    def norm_of(self, a: np.ndarray) -> np.ndarray:
        """Reward norm ||theta||_s of dye values a[..., y, x] (same value as shear_mixing.sobolev_norm)."""
        F = np.fft.fft2(a, axes=(-2, -1))
        return np.sqrt(self.L ** 2 * np.sum(np.abs(F / (self.N * self.N)) ** 2 * self._ws, axis=(-2, -1)))

    def instant_phase(self, a: np.ndarray, k: int) -> np.ndarray:
        """Instantaneously optimal phase psi = -arg Z for the shear of step k (dye values a[..., y, x])."""
        return np.mod(-_angle(self._Z(self._coeffs(np.fft.fft2(a, axes=(-2, -1)), k, orient=True))), 2 * np.pi)

    def features(self, a: np.ndarray, k: int = 0) -> np.ndarray:
        """Observation features (without the time features) of dye values a[..., y, x] at step k."""
        return self.analyze(a, k)[0]

    def _advance(self, theta: CenteredGrid, u: tuple) -> CenteredGrid:
        if self._exact is not None:
            return self._exact(theta, u)
        return sm.S(theta, u, self.tau, self.kappa, self.n_sub)

    def _measure(self, theta: CenteredGrid) -> float:
        return float(self.norm_of(sm.to_numpy(theta)))

    def time_features(self, k: int) -> list:
        return [k / self.max_steps] + ([k % 2] if self.alternate else [])

    def _update(self):
        """Analyse the current state: observation features, psi and the reward norm."""
        feats, psi, norm = self.analyze(sm.to_numpy(self.theta), self.k)
        self._feats, self._psi, self._norm = feats, (None if psi is None else float(psi)), float(norm)

    def _get_obs(self) -> np.ndarray:
        obs = np.concatenate([self._feats, self.time_features(self.k)]).astype(np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _get_info(self) -> dict:
        return {'step': self.k, 'norm': self._norm, 'norm_ratio': self._norm / self._norm0,
                'mix_norm': float(sm.mix_norm(self.theta)), 'variance': float(sm.sobolev_norm(self.theta, 0))}

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        theta0 = None if options is None else options.get('theta0')
        if theta0 is None:
            self.theta = sm.smooth_noise(self.N, self.L, seed=int(self.np_random.integers(2 ** 31)), n0=self.init_n0)
        elif callable(theta0):                                  # a function f(x, y)
            self.theta = sm.from_numpy(sm.grid_values(theta0, self.N, self.L), self.L)
        elif isinstance(theta0, np.ndarray):
            self.theta = sm.from_numpy(theta0, self.L)
        else:
            self.theta = theta0
        self.k = 0
        self._update()
        self._norm0 = self._norm
        self._vmax = float(np.abs(sm.to_numpy(self.theta)).max()) or 1.0
        return self._get_obs(), self._get_info()

    def step(self, action):
        if self.theta is None:
            raise RuntimeError('call reset() before step()')
        u = self.decode_action(action)
        self.theta = self._advance(self.theta, u)
        self.k += 1
        old_norm = self._norm
        self._update()
        reward = float(np.log(max(old_norm, 1e-300)) - np.log(max(self._norm, 1e-300)))
        terminated = self.k >= self.max_steps
        info = self._get_info()
        info['action'] = u
        return self._get_obs(), reward, terminated, False, info

    def render(self):
        if self.render_mode != 'rgb_array' or self.theta is None:
            return None
        from matplotlib import colormaps
        a = sm.to_numpy(self.theta)
        img = colormaps['RdBu_r'](0.5 + 0.5 * np.clip(a / self._vmax, -1, 1))[::-1, :, :3]   # row 0 = top
        return (255 * img).astype(np.uint8)

    # ------------------------------------------------------------------ for baselines and debugging
    def lookahead(self) -> np.ndarray:
        """Reward of every (discrete) action from the current state, without changing the state.
        Taking the argmax gives the greedy one-step baseline."""
        if self.n_phases is None:
            raise ValueError('lookahead needs a discrete action space')
        rewards = np.empty(self.action_space.n)
        for a in range(self.action_space.n):
            new_norm = self._measure(self._advance(self.theta, self.decode_action(a)))
            rewards[a] = np.log(max(self._norm, 1e-300)) - np.log(max(new_norm, 1e-300))
        return rewards


class ShearMixingVecEnv(VectorEnv):
    """`num_envs` copies of ShearMixingEnv, advanced together by one batched PhiFlow call per step.

    Same task, spaces and keyword arguments as ShearMixingEnv; both solvers work batched, and
    solver='exact' is the fastest here. All copies start and end their episodes together (the horizon
    is fixed), so there is no automatic reset: call reset() again after `max_steps` steps.
    reset(options={'seeds': [...]}) fixes the initial dye fields (one smooth_noise seed per copy),
    e.g. for evaluating several policies on the same test set. reset(options={'theta0': theta0}) starts
    from given fields instead: a function f(x, y) or an (N, N) array (the same field for every copy),
    a list of num_envs functions or arrays, or an array of shape (num_envs, N, N); arrays hold the
    values a[..., j, i] = theta(x_i, y_j) at the cell centres x_i = (i + 1/2) L / N."""

    metadata = {'autoreset_mode': AutoresetMode.DISABLED, 'render_modes': []}

    def __init__(self, num_envs: int = 64, **env_kwargs):
        self.template = ShearMixingEnv(**env_kwargs)          # holds the task definition
        self.num_envs = num_envs
        self.single_observation_space = self.template.observation_space
        self.single_action_space = self.template.action_space
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self.theta: Optional[CenteredGrid] = None             # batched field, batch dimension 'env'
        self.k = 0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        t = self.template
        options = options or {}
        if options.get('theta0') is not None:                   # given initial fields
            theta0 = options['theta0']
            if callable(theta0) or isinstance(theta0, (list, tuple)):
                fs = [theta0] if callable(theta0) else theta0
                theta0 = np.stack([sm.grid_values(f, t.N, t.L) if callable(f) else np.asarray(f, dtype=np.float64)
                                   for f in fs])
                theta0 = theta0[0] if callable(options['theta0']) else theta0
            a = np.asarray(theta0, dtype=np.float64)
            if a.ndim == 2:
                a = np.broadcast_to(a, (self.num_envs,) + a.shape)
            if a.shape != (self.num_envs, t.N, t.N):
                raise ValueError(f'theta0 must have shape ({t.N}, {t.N}) or ({self.num_envs}, {t.N}, {t.N})')
            a = np.array(a)
        else:                                                   # smooth random fields
            seeds = options.get('seeds')
            if seeds is None:
                seeds = self.np_random.integers(2 ** 31, size=self.num_envs)
            if len(seeds) != self.num_envs:
                raise ValueError('need one seed per environment')
            a = np.stack([sm.smooth_noise_array(t.N, t.L, seed=int(s), n0=t.init_n0) for s in seeds])
        self.theta = CenteredGrid(math.tensor(a, batch('env'), spatial('y,x')), PERIODIC, bounds=Box(x=t.L, y=t.L))
        self.k = 0
        self._update(a)
        self._norm0 = self._norm
        return self._get_obs(), self._get_info()

    def _update(self, a: Optional[np.ndarray] = None):
        """Analyse the current states (one FFT each): observation features, psi and reward norms."""
        a = self.theta.values.numpy('env,y,x') if a is None else a
        self._feats, self._psi, self._norm = self.template.analyze(a, self.k)

    def _measure(self, theta: CenteredGrid) -> np.ndarray:
        return self.template.norm_of(theta.values.numpy('env,y,x'))

    def _get_obs(self) -> np.ndarray:
        t = self.template
        time = np.tile(np.asarray(t.time_features(self.k), dtype=np.float64), (self.num_envs, 1))
        obs = np.concatenate([self._feats, time], axis=1).astype(np.float32)
        return np.clip(obs, t.observation_space.low, t.observation_space.high)

    def _get_info(self) -> dict:
        return {'step': self.k, 'norm_ratio': self._norm / self._norm0}

    def _solve(self, theta: CenteredGrid, direction: str, phase) -> CenteredGrid:
        t = self.template
        if t._exact is not None:
            return t._exact(theta, (direction, t.A, phase))
        return sm.S(theta, (direction, t.A, phase), t.tau, t.kappa, t.n_sub)

    def _advance(self, theta: CenteredGrid, dirs: np.ndarray, phases: np.ndarray) -> CenteredGrid:
        phase = math.tensor(phases, batch('env'))
        if (dirs == dirs[0]).all():
            return self._solve(theta, str(dirs[0]), phase)
        sx = self._solve(theta, 'x', phase)                    # mixed directions:
        sy = self._solve(theta, 'y', phase)                    # compute both, then select
        return sx.with_values(math.where(math.tensor(dirs == 'x', batch('env')), sx.values, sy.values))

    def step(self, actions):
        if self.theta is None:
            raise RuntimeError('call reset() before step()')
        if self.k >= self.template.max_steps:
            raise RuntimeError('the episodes have ended; call reset()')
        dirs, phases = self.template.decode_actions(actions, self.k, self._psi)
        self.theta = self._advance(self.theta, dirs, phases)
        self.k += 1
        old_norm = self._norm
        self._update()
        rewards = np.log(np.maximum(old_norm, 1e-300)) - np.log(np.maximum(self._norm, 1e-300))
        terminated = np.full(self.num_envs, self.k >= self.template.max_steps)
        truncated = np.zeros(self.num_envs, dtype=bool)
        return self._get_obs(), rewards, terminated, truncated, self._get_info()

    def lookahead(self) -> np.ndarray:
        """Immediate reward of every discrete action for every copy, shape (num_envs, n_actions).
        The row-wise argmax is the greedy one-step baseline."""
        t = self.template
        if t.n_phases is None:
            raise ValueError('lookahead needs a discrete action space')
        out = np.empty((self.num_envs, t.action_space.n))
        for a in range(t.action_space.n):
            dirs, phases = t.decode_actions(np.full(self.num_envs, a), self.k, self._psi)
            new_norm = self._measure(self._advance(self.theta, dirs, phases))
            out[:, a] = np.log(np.maximum(self._norm, 1e-300)) - np.log(np.maximum(new_norm, 1e-300))
        return out


if 'ShearMixing-v0' not in gym.registry:
    gym.register(id='ShearMixing-v0', entry_point='shear_mixing_env:ShearMixingEnv')
