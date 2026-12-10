from functools import lru_cache

import gymnasium as gym
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from phi.torch.flow import PERIODIC, Box, CenteredGrid, advect, channel, diffuse, math, vec

__all__ = ["TorusMixingEnv", "LogVarianceEnv", "HMinusOneEnv", "LogHMinusOneEnv",
           "ENV_ID", "LOG_ENV_ID", "H_MINUS_ONE_ENV_ID", "LOG_H_MINUS_ONE_ENV_ID",
           "ENV_IDS", "HORIZON", "with_time", "h_minus_one_norm", "initial_dye",
           "comparison_fields"]
HORIZON = 300


@lru_cache(maxsize=32)
def _inverse_laplacian_weights(shape):
    nx, ny = shape
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=1 / nx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=1 / ny)
    k_squared = kx[:, None]**2 + ky[None, :]**2
    return np.divide(1, k_squared, out=np.zeros_like(k_squared), where=k_squared > 0)


def h_minus_one_norm(dye):
    """Homogeneous H^-1 norm of the dye fluctuation on the periodic unit square."""
    values = np.asarray(dye, dtype=np.float64)
    spectrum = np.fft.fft2(values - values.mean(), norm="forward")
    return float(np.sqrt(np.sum(_inverse_laplacian_weights(values.shape) * np.abs(spectrum)**2)))


@math.jit_compile(auxiliary_args="dt,kappa,substeps")
def _advance(dye, shears, action, dt, kappa, substeps):
    velocity = shears * action
    moved = advect.semi_lagrangian(dye, velocity, dt)
    return diffuse.explicit(moved, kappa, dt, substeps=substeps), velocity


class TorusMixingEnv(gym.Env):
    '''A normalized dye concentration on the periodic unit square.'''
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}
    reward_metric = "var"
    log_reward = False

    def __init__(self, dye0, dt=0.01, kappa=0.0001, render_mode=None, render_peak=None):
        self.dye0, self.dt, self.kappa = dye0, dt, kappa
        self.render_mode = render_mode
        initial = dye0.values.numpy("x,y")
        shape = (initial.size + 1,) if self.log_reward else initial.shape
        self.observation_space = gym.spaces.Box(0, 1, shape, dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.peak = max(float(initial.max()) if render_peak is None else render_peak, 1e-12)
        self.shears = CenteredGrid(
            lambda x, y: vec(x=math.sin(2 * np.pi * y), y=math.sin(2 * np.pi * x)),
            PERIODIC, bounds=dye0.bounds, resolution=dye0.resolution,
        )
        # Explicit 2D diffusion requires kappa * h * (1/dx² + 1/dy²) <= 1/2.
        nx, ny = initial.shape
        self.substeps = max(1, int(np.ceil(2 * kappa * dt * (nx**2 + ny**2))))

    def _observe(self):
        obs = self.dye.values.numpy("x,y").astype(np.float32, copy=True)
        self.var = float(obs.var(dtype=np.float64))
        info = {"var": self.var, "h_minus_one": h_minus_one_norm(obs)}
        if self.log_reward:
            obs = with_time(obs, self.step_index)
        return obs, info

    def _potential(self, value):
        if self.log_reward:
            return float(np.log(value / self.start_metric + 1e-6))
        return value

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.dye = self.dye0
        self.velocity = None
        self.step_index = 0
        obs, info = self._observe()
        self.start_var = self.var or 1.0
        value = info[self.reward_metric]
        self.start_metric = value or 1.0
        self.potential = self._potential(value)
        return obs, info

    def step(self, action):
        amplitudes = math.tensor(np.asarray(action, dtype=np.float32), channel(vector="x,y"), convert=True)
        self.dye, self.velocity = _advance(self.dye, self.shears, amplitudes, self.dt, self.kappa, self.substeps)
        self.step_index += 1
        obs, info = self._observe()
        potential = self._potential(info[self.reward_metric])
        reward = self.potential - potential
        self.potential = potential
        return obs, reward, self.log_reward and self.step_index == HORIZON, False, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None

        fig = Figure(figsize=(2.56, 2.56), dpi=100, facecolor="white")
        canvas = FigureCanvasAgg(fig)
        margin = 2 / fig.bbox.width  # Two pixels on each side of a tile.
        ax = fig.add_axes((margin, margin, 1 - 2 * margin, 1 - 2 * margin))
        ax.set_axis_off()
        rho = self.dye.values.numpy("y,x")
        ax.imshow(rho, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest",
                  cmap="viridis", vmin=0, vmax=self.peak)

        if self.velocity is not None:
            # Sample about eight arrows per axis. A fixed scale makes speeds comparable across frames.
            dy, dx = ((n + 7) // 8 for n in rho.shape)
            sample = np.s_[:, dy // 2::dy, dx // 2::dx]
            x, y = self.velocity.points.numpy("vector,y,x")[sample]
            u, v = self.velocity.values.numpy("vector,y,x")[sample]
            ax.quiver(x, y, u, v, angles="xy", scale_units="xy", scale=16, pivot="mid",
                      color="white", width=0.005, minlength=0)

        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def with_time(dye, step):
    """Append the fraction of the horizon remaining to each flattened dye grid."""
    flat = dye.reshape(*dye.shape[:-2], -1)
    time_left = np.full((*flat.shape[:-1], 1), (HORIZON - step) / HORIZON, dtype=dye.dtype)
    return np.concatenate((flat, time_left), axis=-1)


class LogVarianceEnv(TorusMixingEnv):
    """Finite-horizon mixing with log reduction in relative dye variance as reward."""
    log_reward = True


class HMinusOneEnv(TorusMixingEnv):
    """Mixing rewarded by the stepwise decrease in the H^-1 norm."""
    reward_metric = "h_minus_one"


class LogHMinusOneEnv(HMinusOneEnv):
    """Finite-horizon mixing with log reduction in the relative H^-1 norm."""
    log_reward = True


ENV_ID = "gymnasium_env/TorusMixing-v0"
LOG_ENV_ID = "gymnasium_env/TorusMixingLogVariance-v0"
H_MINUS_ONE_ENV_ID = "gymnasium_env/TorusMixingHMinusOne-v0"
LOG_H_MINUS_ONE_ENV_ID = "gymnasium_env/TorusMixingLogHMinusOne-v0"
ENV_IDS = {
    "variance-drop": ENV_ID,
    "log-variance": LOG_ENV_ID,
    "h-minus-one": H_MINUS_ONE_ENV_ID,
    "log-h-minus-one": LOG_H_MINUS_ONE_ENV_ID,
}
gym.register(ENV_ID, entry_point=TorusMixingEnv, max_episode_steps=HORIZON)
gym.register(LOG_ENV_ID, entry_point=LogVarianceEnv)
gym.register(H_MINUS_ONE_ENV_ID, entry_point=HMinusOneEnv, max_episode_steps=HORIZON)
gym.register(LOG_H_MINUS_ONE_ENV_ID, entry_point=LogHMinusOneEnv)


def initial_dye(n=32):
    def gaussian(x, y):
        radius_sq = (x - 0.5)**2 + (y - 0.5)**2
        return math.exp(-radius_sq / 0.02) / (2 * np.pi)

    return CenteredGrid(gaussian, PERIODIC, bounds=Box(x=1, y=1), x=n, y=n)


def comparison_fields(n=32):
    blob = initial_dye(n)
    rho = blob.values.numpy("x,y")
    offset = n // 4
    shifted = [np.roll(rho, (i, j), axis=(0, 1))
               for i in (-offset, offset) for j in (-offset, offset)]
    coords = (np.arange(n) + 0.5) / n
    x, y = coords[:, None], coords[None, :]
    diagonal = (x - y + 0.5) % 1 - 0.5
    wavy_band = (y - 0.20 * np.sin(2 * np.pi * x)) % 1 - 0.5
    radius = np.hypot(x - 0.5, y - 0.5)
    patterns = {
        "Two blobs": (shifted[0] + shifted[3]) / 2,
        "Horizontal band": rho.mean(axis=0, keepdims=True),
        "Vertical band": rho.mean(axis=1, keepdims=True),
        "Four blobs": np.mean(shifted, axis=0),
        "Diagonal band": np.exp(-0.5 * (diagonal / 0.08)**2),
        "Ring": np.exp(-0.5 * ((radius - 0.28) / 0.05)**2),
        "Checkerboard": 1 + np.sin(4 * np.pi * x) * np.sin(4 * np.pi * y),
        "Wavy band": np.exp(-0.5 * (wavy_band / 0.065)**2),
    }
    fields = {"Centered blob": blob}
    for name, values in patterns.items():
        values = np.broadcast_to(values, rho.shape) * (rho.mean() / values.mean())
        fields[name] = blob.with_values(math.tensor(values.astype(np.float32), blob.resolution, convert=True))
    return fields
