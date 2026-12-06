import unittest

import gymnasium as gym
import numpy as np

from initial_conditions import initial_dye
from torus_mixing_env import ENV_IDS, HORIZON, h_minus_one_norm


class MixingRewardTests(unittest.TestCase):
    def test_fourier_modes_on_rectangular_grids(self):
        # Orthogonal modes contribute their squared amplitudes divided by 2 |k|².
        for nx, ny in ((32, 25), (47, 30)):
            x = np.arange(nx)[:, None] / nx
            y = np.arange(ny)[None, :] / ny
            dye = 0.4 + 0.2 * np.cos(2*np.pi*(x - 2*y)) + 0.1 * np.sin(6*np.pi*y)
            expected = np.sqrt((0.2**2 / 5 + 0.1**2 / 9) / 2) / (2*np.pi)
            self.assertAlmostEqual(h_minus_one_norm(dye), expected, places=14)
            self.assertAlmostEqual(h_minus_one_norm(dye + 0.3), expected, places=14)
            self.assertAlmostEqual(h_minus_one_norm(np.ones((nx, ny))), 0)

    def test_registered_rewards_and_episode_boundaries(self):
        dye = initial_dye(12)
        for objective, env_id in ENV_IDS.items():
            with self.subTest(objective=objective), gym.make(env_id, dye0=dye) as env:
                timed = objective.startswith("log-")
                metric = "h_minus_one" if "h-minus-one" in objective else "var"
                obs, initial = env.reset()
                self.assertEqual(obs.shape, (145,) if timed else (12, 12))
                total = 0
                for step in range(1, HORIZON + 1):
                    obs, reward, term, trunc, info = env.step(np.array([0.8, -0.4], np.float32))
                    self.assertEqual((term, trunc), (timed and step == HORIZON, not timed and step == HORIZON))
                    if timed:
                        self.assertAlmostEqual(obs[-1], 1 - step/HORIZON, places=6)
                    total += reward
                    start, end = initial[metric], info[metric]
                    expected = np.log1p(1e-6) - np.log(end/start + 1e-6) if timed else start - end
                    self.assertAlmostEqual(total, expected, places=12)
                _, again = env.reset()
                self.assertEqual(again, initial)
                _, reward, _, _, info = env.step(np.zeros(2, np.float32))
                start, end = initial[metric], info[metric]
                expected = np.log1p(1e-6) - np.log(end/start + 1e-6) if timed else start - end
                self.assertAlmostEqual(reward, expected, places=12)

    def test_uniform_dye(self):
        dye = initial_dye(12)
        uniform = dye.with_values(dye.values * 0 + 0.25)
        for env_id in ENV_IDS.values():
            with self.subTest(env_id=env_id), gym.make(env_id, dye0=uniform) as env:
                env.reset()
                _, reward, _, _, info = env.step(np.zeros(2, np.float32))
                self.assertEqual(info, {"var": 0., "h_minus_one": 0.})
                self.assertEqual(reward, 0.)


if __name__ == "__main__":
    unittest.main()
