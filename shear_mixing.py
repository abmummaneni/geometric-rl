"""
shear_mixing — the solution operator S_tau^u of the advection-diffusion equation on the
flat torus T^2 = [0, L)^2 for (alternating) shear flows, built on PhiFlow.

    d_t theta + u . grad(theta) = kappa * Laplace(theta),      div u = 0,

    S_tau^u : theta(0) -> theta(tau)        (u is held fixed on [0, tau]).

An action u is a shear flow, written as a tuple
    ('x', A, phi)   horizontal shear  u = (A sin(2 pi y / L + phi), 0)
    ('y', A, phi)   vertical shear    u = (0, A sin(2 pi x / L + phi))
or, for a general shear profile f (a function of the coordinate, given as a PhiFlow tensor),
    ('x', f)        u = (f(y), 0)
    ('y', f)        u = (0, f(x))

Discretisation
--------------
* grid: PhiFlow CenteredGrid with N x N cells, PERIODIC boundary, Box(x=L, y=L)
* diffusion H_t = exp(t kappa Laplace): exact Fourier multiplier
* transport T_t along a shear u = (f(y), 0): exact, every row is translated by t f(y)
  (a phase factor in Fourier space)
* Strang splitting: S_tau^u ~ (H_{h/2} T_h H_{h/2})^n with h = tau / n; error O(h^2)

For a horizontal shear the x-part of the Laplacian commutes with the transport, so it is
applied once, exactly; the field stays in (x-Fourier, y-physical) space for the whole
action and each substep needs only one pair of 1D FFTs along y.

Importing this module switches PhiFlow to 64-bit floats (PhiFlow's default is 32-bit).
"""
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.linalg import expm
from phi.flow import CenteredGrid, Box, PERIODIC, math, spatial, vec, PI

math.set_global_precision(64)

__all__ = ['domain', 'shear_profile', 'shear_velocity', 'heat', 'transport', 'S',
           'sobolev_norm', 'mix_norm', 'tail_fraction', 'smooth_noise', 'smooth_noise_array', 'to_numpy', 'from_numpy',
           'grid_values',
           'ExactSineShear', 'single_shear', 'alternating', 'rollout']

_OTHER = {'x': 'y', 'y': 'x'}


# ----------------------------------------------------------------------------- grid helpers
def domain(N: int = 64, L: float = 1.0) -> dict:
    """Keyword arguments for PhiFlow grids on the periodic torus [0, L)^2 with N x N cells."""
    return dict(x=N, y=N, bounds=Box(x=L, y=L))


def to_numpy(theta: CenteredGrid) -> np.ndarray:
    """Values as a NumPy array a[j, i] = theta(x_i, y_j) (rows = y, columns = x)."""
    return theta.values.numpy('y,x')


def from_numpy(a: np.ndarray, L: float = 1.0) -> CenteredGrid:
    """Inverse of `to_numpy`: a periodic CenteredGrid on [0, L)^2."""
    return CenteredGrid(math.tensor(a, spatial('y,x')), PERIODIC, bounds=Box(x=L, y=L))


def grid_values(f, N: int = 64, L: float = 1.0) -> np.ndarray:
    """Values a[j, i] = f(x_i, y_j) of a function f(x, y) on T^2 = [0, L)^2 at the cell centres
    x_i = (i + 1/2) L / N. f is called once with NumPy arrays X, Y, e.g. lambda x, y: np.sin(2*np.pi*x).
    The solvers then evolve the trigonometric interpolant of these values (degree < N/2 per variable),
    which is f itself when f is a trigonometric polynomial of lower degree."""
    c = (np.arange(N) + 0.5) * L / N
    X, Y = np.meshgrid(c, c)
    return np.array(np.broadcast_to(np.asarray(f(X, Y), dtype=np.float64), (N, N)))


def _direction(u) -> str:
    if u[0] not in _OTHER:
        raise ValueError(f"the first entry of an action must be 'x' or 'y', got {u[0]!r}")
    return u[0]


# ----------------------------------------------------------------------------- shear flows
def shear_profile(u, coord, L):
    """Profile of the shear `u` evaluated at `coord` (coordinate across the flow, in [0, L))."""
    if len(u) == 2 and callable(u[1]):
        return u[1](coord)
    _, A, phi = u
    return A * math.sin(2 * PI * coord / L + phi)


def shear_velocity(u, N: int = 64, L: float = 1.0) -> CenteredGrid:
    """The velocity field of the action `u` as a periodic CenteredGrid (for plotting, or for
    PhiFlow's own advection functions)."""
    d = _direction(u)
    o = _OTHER[d]

    def f(p):
        prof, zero = shear_profile(u, p[o], L), 0 * p[d]
        return vec(x=prof, y=zero) if d == 'x' else vec(x=zero, y=prof)

    return CenteredGrid(f, PERIODIC, **domain(N, L))


# ----------------------------------------------------------------------------- the two exact sub-steps
def heat(theta: CenteredGrid, kappa: float, t: float) -> CenteredGrid:
    """H_t theta = exp(t kappa Laplace) theta, exact (Fourier multiplier exp(-kappa |2 pi xi|^2 t))."""
    if kappa == 0 or t == 0:
        return theta
    xi = math.fftfreq(theta.resolution, dx=theta.dx)               # frequencies (cycles per unit length)
    mult = math.exp(-kappa * t * (2 * PI) ** 2 * math.squared_norm(xi))
    return theta.with_values(math.real(math.ifft(math.fft(theta.values) * mult)))


def transport(theta: CenteredGrid, u, t: float) -> CenteredGrid:
    """T_t theta: exact transport along the shear `u` for time t (kappa = 0):
         ('x', ...):  theta(x, y) -> theta(x - t f(y), y)   (row y is translated by t f(y))
         ('y', ...):  theta(x, y) -> theta(x, y - t f(x))   (column x is translated by t f(x))"""
    d = _direction(u)
    o = _OTHER[d]
    xi = math.fftfreq(theta.resolution, dx=theta.dx)[d]
    shift = t * shear_profile(u, theta.points[o], theta.bounds.size.vector[o])
    keep = math.where(abs(xi * theta.dx.vector[d]) < 0.5 - 1e-9, 1., 0.)    # drop the Nyquist mode
    c = math.fft(theta.values, d) * math.exp(-2j * PI * xi * shift) * keep
    return theta.with_values(math.real(math.ifft(c, d)))


# ----------------------------------------------------------------------------- S_tau^u
def S(theta: CenteredGrid, u, tau: float, kappa: float, n_sub: int = 32) -> CenteredGrid:
    """S_tau^u theta: solve d_t theta + u . grad theta = kappa Laplace theta on [0, tau] with u fixed.

    Strang splitting with n_sub substeps (relative error ~ 1e-4 for n_sub = 32, tau = 0.5, A = 1,
    and it decreases like 1 / n_sub^2). u = None means pure diffusion. Batch dimensions of theta
    (and of the phase of u) are supported, e.g. to run several environments at once."""
    if u is None:
        return heat(theta, kappa, tau)
    d = _direction(u)
    if kappa == 0:
        return transport(theta, u, tau)                               # exact
    if n_sub < 1:
        raise ValueError('n_sub must be >= 1')
    o = _OTHER[d]
    h = tau / n_sub
    xi = math.fftfreq(theta.resolution, dx=theta.dx)
    xi_d, xi_o = xi[d], xi[o]
    keep = math.where(abs(xi_d * theta.dx.vector[d]) < 0.5 - 1e-9, 1., 0.)
    shift = h * shear_profile(u, theta.points[o], theta.bounds.size.vector[o])
    phase = math.exp(-2j * PI * xi_d * shift) * keep               # T_h in (xi_d, o)-space
    heat_d = math.exp(-kappa * tau * (2 * PI * xi_d) ** 2)         # diffusion along d commutes with T_h
    half_o = math.exp(-kappa * h / 2 * (2 * PI * xi_o) ** 2)       # H_{h/2} across the flow
    full_o = half_o ** 2
    c = math.fft(theta.values, d) * heat_d * keep
    c = math.ifft(math.fft(c, o) * half_o, o)
    for m in range(n_sub):
        c = c * phase
        c = math.ifft(math.fft(c, o) * (full_o if m < n_sub - 1 else half_o), o)
    return theta.with_values(math.real(math.ifft(c, d)))


# ----------------------------------------------------------------------------- mixing measures
def sobolev_norm(theta: CenteredGrid, s: float = 0.0):
    """Homogeneous Sobolev norm ||theta||_{H^s}, mean removed:
       ( |T^2| sum_{k != 0} |2 pi k|^{2s} |theta_hat(k)|^2 )^{1/2}.
       s = 0: ||theta - mean||_{L^2};  s = -1: mix-norm;  s = 1: ||grad theta||_{L^2}."""
    c = math.fft(theta.values) / theta.resolution.volume
    k2 = (2 * PI) ** 2 * math.squared_norm(math.fftfreq(theta.resolution, dx=theta.dx))
    w = math.where(k2 > 0, math.where(k2 > 0, k2, 1.) ** s, 0.)
    return math.sqrt(theta.bounds.volume * math.sum(w * abs(c) ** 2, spatial))


def mix_norm(theta: CenteredGrid):
    """The H^{-1} mix-norm ||theta||_{H^{-1}}."""
    return sobolev_norm(theta, -1)


def tail_fraction(theta: CenteredGrid):
    """Resolution check: fraction of the variance in modes with |n|_inf > N/3.
    Below 1e-4 the spatial error is negligible; above 1e-3 increase N."""
    c2 = abs(math.fft(theta.values)) ** 2
    f = math.fftfreq(theta.resolution)                                # n / N
    E = c2 * (math.squared_norm(f) > 0)
    return math.sum(E * (math.max(abs(f), 'vector') > 1 / 3), spatial) / math.sum(E, spatial)


# ----------------------------------------------------------------------------- initial data
def smooth_noise_array(N: int = 64, L: float = 1.0, seed: int = 0, n0: float = 3.0, m: int = 12) -> np.ndarray:
    """`smooth_noise` as a NumPy array a[j, i] = theta(x_i, y_j)."""
    rng = np.random.default_rng(seed)
    p = np.arange(-m, m + 1)
    C = (rng.standard_normal((2 * m + 1,) * 2) + 1j * rng.standard_normal((2 * m + 1,) * 2)) \
        * np.exp(-(p[:, None] ** 2 + p[None, :] ** 2) / (2 * n0 ** 2))
    C[m, m] = 0                                                        # mean 0
    xc = (np.arange(N) + 0.5) * L / N                                  # PhiFlow cell centres
    E = np.exp(2j * np.pi * np.outer(xc, p) / L)
    a = (E @ C @ E.T).real
    return a / np.sqrt(L * L * np.mean(a * a))                         # L^2 norm 1


def smooth_noise(N: int = 64, L: float = 1.0, seed: int = 0, n0: float = 3.0, m: int = 12) -> CenteredGrid:
    """Smooth random field (like PhiFlow's Noise(), but band-limited to |n| <= m, so that it is
    exactly resolved): mean 0, L^2 norm 1, most energy at wavenumbers |n| <~ n0."""
    return from_numpy(smooth_noise_array(N, L, seed, n0, m), L)


# ----------------------------------------------------------------------------- exact reference
class ExactSineShear:
    """Exact-in-time S_tau^u for sine shears of a fixed amplitude A (any phase, either direction).

    Fourier-Galerkin truncation to |n| < N/2: for each x-wavenumber k the dynamics is the
    tridiagonal linear ODE
        dc_{k,l}/dt = -kappa (k^2 + l^2) c_{k,l} - (A k / 2) (e^{i phi} c_{k,l-l0} - e^{-i phi} c_{k,l+l0}),
    solved by a matrix exponential that is precomputed once. A phase is a translation across
    the flow, i.e. a conjugation by diag(e^{i q phi}). NumPy/SciPy only; no batch dimensions.
    Used to verify `S`; it can also replace `S` when the amplitude is fixed."""

    def __init__(self, N: int, L: float, A: float, tau: float, kappa: float):
        self.N, self.L, self.A = N, L, A
        l0 = 2 * np.pi / L
        self.q = np.arange(-N // 2 + 1, N // 2)
        kx = l0 * np.arange(N // 2)
        n = len(self.q)
        i = np.arange(n)
        M = np.zeros((len(kx), n, n), dtype=complex)
        M[:, i, i] = -kappa * (kx[:, None] ** 2 + (l0 * self.q[None, :]) ** 2)
        M[:, i[1:], i[1:] - 1] = -A * kx[:, None] / 2
        M[:, i[:-1], i[:-1] + 1] = +A * kx[:, None] / 2
        self.E = expm(tau * M)
        pos = {v: j for j, v in enumerate(np.fft.fftfreq(N, d=1 / N).astype(int))}
        self.rows = np.array([pos[v] for v in self.q])

    def __call__(self, theta: CenteredGrid, u) -> CenteredGrid:
        """S_tau^u theta. theta may have one batch dimension (e.g. 'env'); the phase of u may then be a
        tensor along that dimension (one phase per copy)."""
        d, A, phi = u
        if A != self.A:
            raise ValueError(f'amplitude {A} differs from the precomputed amplitude {self.A}')
        N = self.N
        bdims = theta.shape.batch
        if bdims.rank > 1:
            raise ValueError('at most one batch dimension is supported')
        a = theta.values.numpy(bdims.names + ('y', 'x')).reshape(-1, N, N)   # (B, N, N)
        B = a.shape[0]
        ph = math.expand(math.tensor(phi), bdims).numpy(bdims.names).reshape(-1) if isinstance(phi, math.Tensor) \
            else np.full(B, float(phi))
        if d == 'y':
            a = a.transpose(0, 2, 1)                                   # vertical = transposed horizontal
        c = np.fft.rfft2(a)                                            # (B, N, N/2 + 1)
        cq = c[:, self.rows, : N // 2].transpose(0, 2, 1)              # (B, kx, q)
        D = np.exp(1j * self.q[None, :] * (ph[:, None] + np.pi / N))   # cell centres sit at (j + 1/2) dx
        cq = cq / D[:, None, :]
        cq = np.matmul(cq.transpose(1, 0, 2), self.E.transpose(0, 2, 1)).transpose(1, 0, 2)   # E_k applied
        cq = cq * D[:, None, :]
        out = np.zeros_like(c)
        out[:, self.rows, : N // 2] = cq.transpose(0, 2, 1)
        r = np.fft.irfft2(out, s=(N, N))
        if d == 'y':
            r = r.transpose(0, 2, 1)
        if bdims.rank == 0:
            return from_numpy(r[0], self.L)
        return CenteredGrid(math.tensor(r, bdims, spatial('y,x')), PERIODIC, bounds=theta.bounds)


# ----------------------------------------------------------------------------- policies and rollouts
def single_shear(A: float = 1.0, phase: float = 0.0) -> Callable:
    """Baseline policy: always the same horizontal shear."""
    return lambda theta, k, rng: ('x', A, phase)


def alternating(A: float = 1.0, random_phase: bool = False) -> Callable:
    """Baseline policy: horizontal and vertical sine shears in turn; phase 0 (classical sine flow)
    or uniformly random (Pierrehumbert's random sine flow)."""
    return lambda theta, k, rng: ('xy'[k % 2], A, rng.uniform(0, 2 * np.pi) if random_phase else 0.0)


def rollout(policy: Callable, theta0: CenteredGrid, n_steps: int, tau: float, kappa: float,
            n_sub: int = 32, seed: int = 0) -> Tuple[List[CenteredGrid], list]:
    """theta_{k+1} = S_tau^{u_k} theta_k with u_k = policy(theta_k, k, rng).
    Returns ([theta_0, ..., theta_K], [u_0, ..., u_{K-1}])."""
    rng = np.random.default_rng(seed)
    thetas, actions = [theta0], []
    for k in range(n_steps):
        u = policy(thetas[-1], k, rng)
        thetas.append(S(thetas[-1], u, tau, kappa, n_sub))
        actions.append(u)
    return thetas, actions
