"""Equal-mass dye fields on the periodic unit square, in rollout panel order."""

import numpy as np
from phi.torch.flow import Box, CenteredGrid, PERIODIC, math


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
