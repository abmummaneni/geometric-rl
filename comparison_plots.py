"""Interactive Plotly views of saved torus-mixing experiments."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


REWARDS = {
    "variance-drop": ("Variance drop", "#2563a6"),
    "log-variance": ("Log variance", "#c05a09"),
    "h-minus-one": ("H⁻¹ drop", "#00836d"),
    "log-h-minus-one": ("Log H⁻¹", "#8e458f"),
    "diffusion": ("Diffusion only", "#707780"),
}
METRIC_LABELS = ("Variance remaining", "H⁻¹ norm remaining")


@dataclass(frozen=True, order=True)
class Run:
    algorithm: str
    reward: str
    arch: str
    budget: int


@dataclass
class Study:
    training: dict
    rollouts: dict
    diffusion: tuple

    @property
    def algorithms(self):
        return sorted({r.algorithm for r in self.training})


def mean_curve(groups):
    steps = sorted(groups)
    return steps, np.array([np.mean(groups[step], axis=0) for step in steps])


def load_study(directory, seed=42):
    """Read saved CSVs, taking equal-weight means over fields and action seeds."""
    directory = Path(directory)
    training = {}
    by_identity = defaultdict(list)
    for path in sorted(directory.glob("*/run.json")):
        meta = json.loads(path.read_text())
        if seed != meta["seed"]:
            continue
        arch = "×".join(map(str, meta["hidden_layers"]))
        run = Run(meta["algorithm"], meta["objective"], arch, meta["transitions"])
        if run in training:
            raise ValueError(f"Duplicate configuration for seed {seed}: {run}")
        by_identity[run.algorithm, run.reward, str(run.budget)].append(arch)
        groups = defaultdict(list)
        with path.with_name("episodes.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                groups[int(row["transitions"])].append(
                    [float(row[f"final_{m}"]) / float(row[f"initial_{m}"]) for m in ("var", "h_minus_one")])
        training[run] = mean_curve(groups)
    if not training:
        raise ValueError(f"No saved training runs for seed {seed} in {directory}")

    groups = defaultdict(lambda: defaultdict(list))
    with (directory / "comparison" / "rollouts.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            mode = row["action_mode"]
            run = None
            if mode != "zero":
                if int(row["training_seed"]) != seed:
                    continue
                algo, reward, budget = row["algorithm"], row["objective"], row["training_transitions"]
                # The original single-architecture CSV predates the architecture column.
                if "architecture" in row:
                    arch = row["architecture"].replace("x", "×")
                else:
                    arch, = by_identity[algo, reward, budget]
                run = Run(algo, reward, arch, int(budget))
            groups[mode, run][int(row["step"])].append((float(row["var_fraction"]), float(row["h_minus_one_fraction"])))
    baseline = mean_curve(groups.pop(("zero", None)))
    curves = {key: mean_curve(group) for key, group in groups.items()}
    return Study(training, curves, baseline)


def add_line(fig, panel, x, y, name, color, group, *, legend, markers=False, dashed=False):
    fig.add_trace(go.Scatter(
        x=x, y=y.tolist(), name=name, legendgroup=group, showlegend=legend,
        mode="lines+markers" if markers else "lines",
        line=dict(color=color, width=2, dash="dash" if dashed else "solid"),
        hovertemplate="%{x:,} · %{y:.3%}<extra>%{fullData.name}</extra>",
    ), row=panel[0], col=panel[1])


def finish_figure(fig, title, choices, trace_choices, default):
    """A dropdown switches complete sets of traces, preserving ordinary legend controls."""
    active = choices.index(default)
    for trace, choice in zip(fig.data, trace_choices, strict=True):
        trace.visible = choice == default
    menus = []
    if len(choices) > 1:
        buttons = [dict(label=c, method="update", args=[{"visible": [key == c for key in trace_choices]}])
                   for c in choices]
        menus = [dict(buttons=buttons, active=active, x=0, xanchor="left", y=1.12, yanchor="bottom")]
    ticks = [factor * 10.**exp for exp in range(-9, 2) for factor in (1, 2, 5)]
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{t:.4g}%" for t in np.array(ticks) * 100])
    # Keep the same physical scale when switching networks or checkpoints.
    ranges = defaultdict(list)
    for trace in fig.data:
        axis = fig.layout["yaxis" + trace.yaxis[1:]]
        values = np.asarray(trace.y, dtype=float)
        positive = values[values > 0]
        if positive.size:
            ranges[axis.matches or trace.yaxis].extend([positive.min(), positive.max()])
    for axis_id, bounds in ranges.items():
        upper = np.ceil(2 * np.log10(max(bounds))) / 2
        lower = min(upper - 0.5, np.floor(2 * np.log10(min(bounds))) / 2)
        fig.layout["yaxis" + axis_id[1:]].range = [lower - 0.025, upper + 0.025]
    fig.update_layout(template="plotly_white", title=dict(text=title, x=0.015, y=0.98),
                      height=620, margin=dict(l=80, r=25, t=145 if menus else 85, b=80),
                      legend=dict(orientation="h", y=-0.16, x=0), updatemenus=menus)
    return fig


def reward_figure(study, mode):
    """Compare rewards with a selectable network and, for policy rollouts, budget."""
    training = mode == "training"
    titles = {"training": "Mixing during training", "deterministic": "Mixing with deterministic actions",
              "sampled": "Mixing with sampled actions"}
    title = titles[mode]
    algorithms = study.algorithms
    fig = make_subplots(rows=2, cols=len(algorithms), shared_xaxes=True, shared_yaxes=True,
                        column_titles=[a.upper() for a in algorithms], vertical_spacing=0.15)
    choices, trace_choices = [], []
    settings = sorted({(r.arch, 0 if training else r.budget) for r in study.training})
    for arch, budget in settings:
        choice = f"MLP {arch}" if training else f"MLP {arch} · {budget:,} transitions"
        choices.append(choice)
        seen = set()
        for col, algo in enumerate(algorithms, 1):
            for reward, (label, color) in REWARDS.items():
                if reward == "diffusion":
                    if training:
                        continue
                    x, y = study.diffusion
                else:
                    runs = [r for r in study.training if r.arch == arch and r.algorithm == algo
                            and r.reward == reward and (training or r.budget == budget)]
                    if not runs:
                        continue
                    run = max(runs, key=lambda r: r.budget)
                    x, y = study.training[run] if training else study.rollouts[mode, run]
                if not len(x):
                    continue
                for row in (1, 2):
                    add_line(fig, (row, col), x, y[:, row - 1], label, color, choice + reward,
                             legend=reward not in seen, dashed=reward == "diffusion")
                    seen.add(reward)
                    trace_choices.append(choice)
    for row, name in enumerate(METRIC_LABELS, 1):
        fig.update_yaxes(title_text=f"{name} (log)", row=row, col=1)
    fig.update_xaxes(title_text="Training transitions" if training else "Episode step", row=2)
    default = next((c for c in choices if "512×512×256" in c and (training or "55,296" in c)), choices[-1])
    return finish_figure(fig, title, choices, trace_choices, default)


def budget_figure(study):
    """Compare final mixing at each saved checkpoint, with one line per architecture."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=METRIC_LABELS, horizontal_spacing=0.13)
    choices, trace_choices = [], []
    arches = sorted({r.arch for r in study.training}, key=lambda a: tuple(map(int, a.split("×"))))
    colors = ("#007f86", "#b34e11", "#775492", "#435eb1")
    for algo in study.algorithms:
        for reward, (label, _) in REWARDS.items():
            runs = [r for r in study.training if r.algorithm == algo and r.reward == reward]
            if not runs:
                continue
            for mode in ("sampled", "deterministic"):
                choice = f"{algo.upper()} · {label} · {mode}"
                choices.append(choice)
                for i, arch in enumerate(arches):
                    selected = sorted((r for r in runs if r.arch == arch), key=lambda r: r.budget)
                    if not selected:
                        continue
                    x = [r.budget for r in selected]
                    y = np.array([study.rollouts[mode, r][1][-1] for r in selected])
                    for col in (1, 2):
                        add_line(fig, (1, col), x, y[:, col - 1], arch, colors[i % len(colors)], choice + arch,
                                 legend=col == 1, markers=True)
                        trace_choices.append(choice)
    budgets = sorted({r.budget for r in study.training})
    fig.update_xaxes(title_text="Training transitions", type="log", tickvals=budgets,
                     ticktext=[f"{n:,}" for n in budgets])
    fig.update_yaxes(title_text="Fraction remaining (log)", row=1, col=1)
    default = "PPO · Log H⁻¹ · sampled"
    return finish_figure(fig, "Mixing after 300 steps", choices, trace_choices,
                         default if default in choices else choices[0])


def export_figures(directory, seed=None):
    output = Path(directory) / "comparison"
    seeds = sorted({json.loads(p.read_text())["seed"] for p in Path(directory).glob("*/run.json")})
    for selected in seeds if seed is None else [seed]:
        study = load_study(directory, selected)
        suffix = f"_seed{selected}" if len(seeds) > 1 else ""
        for mode in ("training", "deterministic", "sampled"):
            name = "training" if mode == "training" else f"rollouts_{mode}"
            reward_figure(study, mode).write_html(output / f"{name}{suffix}.html", include_plotlyjs=True)
        if len({(r.arch, r.budget) for r in study.training}) > 1:
            budget_figure(study).write_html(output / f"architecture_length{suffix}.html", include_plotlyjs=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--seed", type=int, help="plot one training seed (default: each saved seed)")
    args = parser.parse_args()
    export_figures(args.run_dir, args.seed)
