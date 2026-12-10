# Torus mixing
[Challenge the Agent](https://abmummaneni.github.io/geometric-rl/)
## Run

```sh
uv run main.py
```

This trains a PPO agent on a 64 × 64 grid and saves the model, episode metrics, and a rollout video under `runs/ppo`.

### Options

- `--grid-size` sets the grid width and height (64 by default). `--objective` chooses the reward. The default is `log-h-minus-one`, with `h-minus-one`, `log-variance`, and `variance-drop` also available.
- `--steps` sets the number of training transitions (1,050,624 default)
- `--seed`, `--arch`, `--learning-rate`, and `--epochs` default to `42`, `512 512 256`, `0.0003`, and `4`.
- `--run-dir` defaults to `runs/ppo`, `--evaluate-checkpoints` scores each saved model. `--no-video` skips the rollout video.

To score or render a saved model:

```sh
uv run evaluate.py CHECKPOINT_DIR
uv run visualization.py --model CHECKPOINT_DIR/model.zip
```

## Final results

Recorded best-variance PPO checkpoints trained with log H⁻¹ reward. Scores are average percentage remaining on the respective grids across 9 dye fields (actions sampled deterministically). Lower is better.

| Grid | Checkpoint transitions | Variance left | H⁻¹ mix norm left |
| --- | ---: | ---: | ---: |
| 32 × 32 | 12,607,488 | 0.0169% | 1.34% |
| 64 × 64 | 12,902,400 | 0.1110% | 2.53% |


