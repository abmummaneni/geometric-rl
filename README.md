# Torus mixing

A policy controls the amplitudes of two periodic shears that stir a dye field on the unit square. Four Gymnasium environments share the simulator, rendering, and mixing measurements in `torus_mixing_env.py`.

| Training objective | Quantity to reduce | Observation | Discount used in training | Learner reward multiplier |
| --- | --- | --- | ---: | ---: |
| `variance-drop` | Variance | Dye grid | 0.99 | 100,000 |
| `log-variance` | Log relative variance | Flattened dye and time remaining | 1.00 | 1 |
| `h-minus-one` | H⁻¹ norm | Dye grid | 0.99 | 10,000 |
| `log-h-minus-one` | Log relative H⁻¹ norm | Flattened dye and time remaining | 1.00 | 1 |

For either metric $M$, the raw reward is $M_t-M_{t+1}$. The log reward is the decrease in $\log(M_t/M_0+10^{-6})$. A uniform initial field earns zero. In the raw variants Gymnasium truncates the episode at 300 steps. The log variants include the remaining time in the observation and terminate at step 300.

The H⁻¹ reward uses the homogeneous mix-norm of the mean-subtracted dye. With forward-normalized Fourier coefficients on the unit square, the squared norm is the sum of $|\hat\rho_k|^2/(4\pi^2|k|^2)$ over nonzero integer wave vectors. Taking the square root gives the norm used by the reward. Both physical metrics are available in the Gymnasium `info` dictionary as `var` and `h_minus_one`. [Lin, Thiffeault and Doering, *Optimal stirring strategies for passive scalar mixing*](https://arxiv.org/abs/1009.0834)

## Saved comparison

The [run directory](runs/reward_comparison/) contains eight Stable-Baselines3 checkpoints, each trained from scratch for 55,296 transitions with seed 42. PPO and SAC each trained on all four rewards using the same nine 32 × 32 initial fields and 512–512–256 hidden layers. Each checkpoint has a `run.json` with its settings and an `episodes.csv` with unscaled returns and physical measurements for every completed training episode.

Each point in a graph averages the fraction remaining **within each field** and weights the nine fields equally. Lower values mean better mixing.

PPO trained with log H⁻¹ finished lowest on both metrics. After 300 steps it left 0.72% of initial variance and 9.31% of initial H⁻¹ with sampled actions, or 1.63% and 14.42% with deterministic actions. Within SAC, the raw H⁻¹ reward gave the lowest sampled-action endpoints at 2.20% variance and 14.08% H⁻¹ remaining.

- [Training curves](runs/reward_comparison/comparison/training.html) show the terminal fractions in successive training episodes. Each point represents nine complete episodes, one per field.
- [Deterministic rollouts](runs/reward_comparison/comparison/rollouts_deterministic.html) and [sampled rollouts](runs/reward_comparison/comparison/rollouts_sampled.html) follow the saved policies for 300 steps on the training fields. The sampled curves average three paired action seeds (101, 102, 103). The diffusion-only curve uses zero shear.
- [Summary CSV](runs/reward_comparison/comparison/summary.csv) gives the final means. [Rollout CSV](runs/reward_comparison/comparison/rollouts.csv) gives both metric fractions at every step for each field and action seed.

The experiment measures performance on these nine fields for one training seed. The raw and log variants retain the observation, discount, and horizon conventions above, so differences between them can reflect those choices as well as the reward.

## Architecture and training length

Open the [interactive notebook](mixing_comparison.ipynb) for the architecture comparison, training histories, and deterministic and sampled rollout curves. All plots use logarithmic metric axes and show percentages of each field’s initial value. Hover for exact measurements. Each standalone Plotly file also works offline.

| Comparison | What to select |
| --- | --- |
| [Architecture and training budget](runs/architecture_length/comparison/architecture_length.html) | Choose an algorithm, reward and action mode. Lines compare network widths at the three measured budgets. |
| [Training histories](runs/architecture_length/comparison/training.html) | Choose the network. Each reward shows the complete training trajectory. |
| [Deterministic rollouts](runs/architecture_length/comparison/rollouts_deterministic.html) and [sampled rollouts](runs/architecture_length/comparison/rollouts_sampled.html) | Choose the network and checkpoint budget. Diffusion alone is the zero-shear reference. |

The [sweep](runs/architecture_length/) crosses two MLP architectures (64–64 and 512–512–256) with both algorithms and all four rewards. Each of the 16 trajectories starts from scratch with seed 42 and saves its trained policy at 13,824, 55,296 and 110,592 transitions. The three budgets are checkpoints along the same trajectory. The initial fields, algorithm settings and evaluation protocol match the original comparison. The [endpoint CSV](runs/architecture_length/comparison/summary.csv) identifies the architecture and actual training budget for every score.

## Reproduce

From the project root, run the following commands in the project environment.

```sh
uv sync
uv run python main.py --algo both --objective all --steps 55296 --seed 42 --run-dir runs/reward_comparison --no-video
uv run python evaluate.py runs/reward_comparison
uv run python -m unittest
```

Select an individual reward with `--objective` and a trainer with `--algo ppo` or `--algo sac`. Omitting `--no-video` also records a sampled rollout. For Gymnasium use, import `ENV_IDS` from `torus_mixing_env` and call `gym.make(ENV_IDS["log-h-minus-one"], dye0=field)`.


To reproduce the complete architecture sweep, run the following commands from the project root.

```sh
uv run python main.py --algo both --objective all --arch 64 64 --steps 13824 55296 110592 --seed 42 --run-dir runs/architecture_length --no-video
uv run python main.py --algo both --objective all --arch 512 512 256 --steps 13824 55296 110592 --seed 42 --run-dir runs/architecture_length --no-video
uv run python evaluate.py runs/architecture_length
```

To regenerate just the HTML charts from saved measurements, run `uv run python comparison_plots.py runs/architecture_length`. Launch the notebook with `uv run --with jupyterlab jupyter lab mixing_comparison.ipynb`, or open it in VS Code with a Python kernel containing NumPy and Plotly. The notebook reads the CSVs and training histories directly.
