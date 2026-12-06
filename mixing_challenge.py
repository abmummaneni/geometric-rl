"""Play a torus-mixing episode against a deterministic checkpoint in a notebook."""

import json
import warnings
from contextlib import closing
from html import escape
from pathlib import Path

import gymnasium as gym
import numpy as np
from matplotlib import colormaps
from stable_baselines3 import PPO, SAC

from initial_conditions import comparison_fields
from torus_mixing_env import ENV_ID


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = {
    "ppo": (PPO, "ppo_torus_mixing_8fields_524288steps_seed42.zip"),
    "sac": (SAC, "sac_torus_mixing_8fields_524288steps_seed42.zip"),
}


def _match_data(opponent, field):
    if opponent not in CHECKPOINTS:
        raise ValueError(f"Choose an opponent from {list(CHECKPOINTS)}")
    algorithm, filename = CHECKPOINTS[opponent]
    model = algorithm.load(ROOT / "models" / filename, device="cpu")
    n, _ = model.observation_space.shape
    fields = comparison_fields(n)
    if field not in fields:
        raise ValueError(f"Choose a field from {list(fields)}")

    with closing(gym.make(ENV_ID, dye0=fields[field])) as env:
        obs, _ = env.reset()
        # Canvas rows are y and columns are x. Flip y only when painting.
        initial = obs.T.flatten().tolist()
        sim = env.unwrapped
        shears = sim.shears.values.numpy("vector,x,y")
        actions = []
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            actions.append(action.tolist())
            if terminated or truncated:
                break
        return dict(
            field=field, opponent=opponent.upper(), n=n, initial=initial, actions=actions,
            shiftX=(shears[0, 0, :] * n * sim.dt).tolist(),
            shiftY=(shears[1, :, 0] * n * sim.dt).tolist(),
            diffusion=sim.kappa * sim.dt * n**2 / sim.substeps,
            substeps=sim.substeps, fps=sim.metadata["render_fps"],
            colors=colormaps["viridis"](np.linspace(0, 1, 256), bytes=True)[:, :3].tolist(),
        )


def mixing_challenge(opponent="ppo", field="Centered blob"):
    """Display a mouse- and keyboard-controlled match in a Jupyter output cell."""
    from IPython.display import HTML

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\.jit\._trace",
                                message=r"`torch\.jit\.trace(_method)?` is deprecated.*")
        data = _match_data(opponent, field)
    template = (ROOT / "mixing_challenge.html").read_text()
    fragment = template.replace("__MATCH_DATA__", json.dumps(data, separators=(",", ":")))
    # Isolate game keys and styles from the notebook and from other matches.
    document = """<!doctype html><meta name="viewport" content="width=device-width">
<style>
  body { margin: 4px; }
  .btn { font: inherit; padding: 5px 12px; border: 1px solid var(--line);
         border-radius: 5px; background: transparent; color: var(--ink); cursor: pointer; }
  .btn-primary { background: var(--ink); color: light-dark(white, #202525); }
</style>""" + fragment
    return HTML(
        '<div class="torus-notebook-output" style="container-type:inline-size;max-width:708px">'
        '<style>.torus-notebook-output iframe { width:100%; border:0; height:calc(36cqw + 142px) }'
        '@container (max-width:448px) { .torus-notebook-output iframe { height:calc(50cqw + 290px) } }'
        '</style><iframe title="Torus mixing challenge" sandbox="allow-scripts" '
        f'srcdoc="{escape(document, quote=True)}"></iframe></div>'
    )
