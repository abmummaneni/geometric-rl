"""Correctness tests for shear_mixing.py.

Run with   python -m pytest -q   (or simply   python test_shear_mixing.py).
"""
import numpy as np
from phi.flow import CenteredGrid, StaggeredGrid, PERIODIC, field, batch, math, PI

import shear_mixing as sm

N, L, A = 64, 1.0, 1.0
# a finite Fourier sum, so that exact solutions can be written down
MODES = [(1, 2, 1.0, 0.3), (3, 1, 0.5, 1.0), (2, -1, 0.3, 2.0), (0, 3, 0.4, -0.5), (1, -3, 0.2, 0.7)]


def g0(x, y):
    return sum(a * math.cos(2 * PI * (p * x + q * y) / L + b) for p, q, a, b in MODES)


def grid(f):
    return CenteredGrid(f, PERIODIC, **sm.domain(N, L))


def maxabs(f):
    return float(math.max(abs(f.values)))


def S_plain_strang(theta, u, tau, kappa, n_sub):
    """Textbook Strang splitting built from the two sub-steps (what S does, without the shortcuts)."""
    h = tau / n_sub
    theta = sm.heat(theta, kappa, h / 2)
    for m in range(n_sub):
        theta = sm.transport(theta, u, h)
        theta = sm.heat(theta, kappa, h if m < n_sub - 1 else h / 2)
    return theta


def test_transport_is_exact_on_the_periodic_torus():
    th0 = grid(lambda P: g0(P['x'], P['y']))
    t, phi = 0.7, 0.3
    f = lambda s: A * math.sin(2 * PI * s / L + phi)
    # points are carried across the boundary and re-enter on the other side
    assert maxabs(sm.transport(th0, ('x', A, phi), t) - grid(lambda P: g0(P['x'] - t * f(P['y']), P['y']))) < 1e-12
    assert maxabs(sm.transport(th0, ('y', A, phi), t) - grid(lambda P: g0(P['x'], P['y'] - t * f(P['x'])))) < 1e-12
    assert maxabs(sm.S(th0, ('y', A, phi), t, 0.0) - grid(lambda P: g0(P['x'], P['y'] - t * f(P['x'])))) < 1e-12
    # a general shear profile
    prof = lambda s: 0.6 * math.sin(2 * PI * s / L) + 0.3 * math.cos(4 * PI * s / L)
    assert maxabs(sm.transport(th0, ('x', prof), t) - grid(lambda P: g0(P['x'] - t * prof(P['y']), P['y']))) < 1e-12


def test_heat_is_exact():
    th0 = grid(lambda P: g0(P['x'], P['y']))
    kappa, t = 1e-2, 0.7
    exact = grid(lambda P: sum(a * math.exp(-kappa * (2 * PI / L) ** 2 * (p * p + q * q) * t)
                               * math.cos(2 * PI * (p * P['x'] + q * P['y']) / L + b) for p, q, a, b in MODES))
    assert maxabs(sm.heat(th0, kappa, t) - exact) < 1e-12
    assert maxabs(sm.S(th0, None, t, kappa) - exact) < 1e-12


def test_optimised_S_equals_plain_strang():
    th = sm.smooth_noise(N, L, seed=0)
    prof = lambda s: 0.5 * math.sin(2 * PI * s / L) + 0.2 * math.sin(6 * PI * s / L)
    for u in [('x', A, 0.7), ('y', A, 2.1), ('x', prof)]:
        assert maxabs(sm.S(th, u, 0.5, 1e-3, 8) - S_plain_strang(th, u, 0.5, 1e-3, 8)) < 1e-12


def test_mean_conservation_and_energy_identity():
    """||theta(1)||^2 - ||theta(0)||^2 = -2 kappa int_0^1 ||grad theta||^2 dt"""
    th = sm.smooth_noise(N, L, seed=1)
    M, kappa = 400, 1e-3
    h = 1.0 / M
    E0, m0 = float(sm.sobolev_norm(th, 0)) ** 2, float(math.mean(th.values))
    g2 = [float(sm.sobolev_norm(th, 1)) ** 2]
    for _ in range(M):
        th = sm.S(th, ('x', A, 0.4), h, kappa, n_sub=1)
        g2.append(float(sm.sobolev_norm(th, 1)) ** 2)
    lhs = float(sm.sobolev_norm(th, 0)) ** 2 - E0
    rhs = -2 * kappa * h * (sum(g2) - 0.5 * (g2[0] + g2[-1]))
    assert abs(float(math.mean(th.values)) - m0) < 1e-14
    assert abs(lhs - rhs) / abs(rhs) < 1e-4


def test_second_order_convergence_to_the_exact_propagator():
    exact = sm.ExactSineShear(N, L, A, 0.5, 1e-3)
    rng = np.random.default_rng(1)
    th = sm.smooth_noise(N, L, seed=3)
    for m in range(6):                                   # stir first, to get fine structure
        th = exact(th, ('xy'[m % 2], A, rng.uniform(0, 2 * np.pi)))
    u = ('x', A, 1.234)
    ref = exact(th, u)
    e = [maxabs(sm.S(th, u, 0.5, 1e-3, n) - ref) / maxabs(ref) for n in (8, 16, 32)]
    assert e[2] < 2e-4                                   # default n_sub = 32
    assert 3.5 < e[0] / e[1] < 4.5 and 3.5 < e[1] / e[2] < 4.5


def test_velocity_is_divergence_free():
    for u in [('x', A, 0.0), ('y', A, 1.0)]:
        div = field.divergence(StaggeredGrid(sm.shear_velocity(u, N, L), PERIODIC, **sm.domain(N, L)))
        assert maxabs(div) < 1e-12


def test_batch_matches_one_by_one():
    th = sm.smooth_noise(N, L, seed=0)
    phis = np.array([0.1, 1.7, 3.0, 5.5])
    thb = CenteredGrid(math.expand(th.values, batch(env=len(phis))), PERIODIC, bounds=th.bounds)
    out = sm.S(thb, ('y', A, math.tensor(phis, batch('env'))), 0.5, 1e-3, 8)
    for i, p in enumerate(phis):
        one = sm.S(th, ('y', A, float(p)), 0.5, 1e-3, 8)
        assert np.abs(out.values.env[i].numpy('y,x') - sm.to_numpy(one)).max() < 1e-12


def test_rollout_and_policies():
    thetas, actions = sm.rollout(sm.alternating(A, random_phase=True), sm.smooth_noise(N, L), 4, 0.5, 1e-3)
    assert len(thetas) == 5 and [a[0] for a in actions] == ['x', 'y', 'x', 'y']
    assert float(sm.mix_norm(thetas[-1])) < float(sm.mix_norm(thetas[0]))


if __name__ == '__main__':
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith('test_') and callable(f)]
    for name, f in tests:
        f()
        print(f'PASS  {name}')
    print(f'all {len(tests)} tests passed')
