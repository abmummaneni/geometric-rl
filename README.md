# Torus mixing

## Final results

Best-variance PPO checkpoints trained with log H⁻¹ reward. Scores are the mean percentages remaining across nine starting fields after 300 deterministic steps on each agent’s native grid. Lower is better.

| Grid | Checkpoint transitions | Variance left | H⁻¹ mix norm left |
| --- | ---: | ---: | ---: |
| 32 × 32 | 12,607,488 | 0.0169% | 1.34% |
| 64 × 64 | 12,902,400 | 0.1110% | 2.53% |

[Play the 64 × 64 game](https://abmummaneni.github.io/geometric-rl/)

## Run commands

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 stable-baselines3==2.9.2 gymnasium==1.4.0 numpy==2.5.5 \
  phiflow==3.4.0 phiml==1.16.1 matplotlib==3.11.2 moviepy==2.2.1
```

```sh
# Train and evaluate at 64 × 64
python main.py --algo ppo --objective log-h-minus-one --grid-size 64 --seed 42 \
  --steps 13824 55296 110592 $(seq 460800 460800 19814400) \
  --epochs 4 --target-kl 0.02 --learning-rate 0.0003 --final-learning-rate 0.00003 \
  --run-dir runs/ppo64 --evaluate-checkpoints --no-video

# Train and fine-tune at 32 × 32
python main.py --algo ppo --objective log-h-minus-one --grid-size 32 --seed 42 \
  --steps 13824 55296 110592 $(seq 221184 110592 1105920) \
  --run-dir runs/ppo32-base --no-video
python main.py --algo ppo --objective log-h-minus-one --grid-size 32 --seed 42 \
  --warm-start runs/ppo32-base/ppo_log-h-minus-one_512x512x256_1105920steps_seed42/model.zip \
  --steps 13824 110592 221184 $(seq 442368 221184 13713408) 13824000 \
  --epochs 4 --target-kl 0.02 --learning-rate 0.00003 --final-learning-rate 0.000003 \
  --run-dir runs/ppo32 --evaluate-checkpoints --no-video

# Evaluate and render the best 64 × 64 checkpoint
checkpoint=runs/ppo64/ppo_log-h-minus-one_512x512x256_12902400steps_seed42
python evaluate.py "$checkpoint"
python visualization.py --model "$checkpoint/model.zip"
```
