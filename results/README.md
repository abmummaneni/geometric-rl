# Experimental results

These results come from one run of [`notebooks/ppo_training.ipynb`](../notebooks/ppo_training.ipynb) on Google
Colab's free CPU runtime on 30 November 2026. The notebook with all its outputs is in this folder:
[`ppo_training_run.ipynb`](ppo_training_run.ipynb). All settings are the notebook's defaults. The only change is
that section 7 computes the exact optimum for all five classical initial values instead of two. PPO was trained
once, with seed 0.

## The problem

* Dye $\theta$ on the torus $[0,1)^2$ obeys $\partial_t\theta+u\cdot\nabla\theta=\kappa\Delta\theta$ with
  $\kappa=10^{-3}$, computed on a $64\times64$ grid.
* There are $K=20$ steps. Step $k$ applies a sine shear for a time $\tau=0.5$. The shears alternate between
  horizontal, $u=(\sin(2\pi y+\varphi_k),0)$, and vertical, $u=(0,\sin(2\pi x+\varphi_k))$. The controller
  chooses the phase $\varphi_k$ from 8 values.
* The goal is a small mix-norm $\Phi(\theta_K)=\Vert\theta_K\Vert_{\dot H^{-1}}$. All tables report the
  **return** $R=\log\big(\Phi(\theta_0)/\Phi(\theta_K)\big)$. Larger is better, and
  $\Phi(\theta_K)/\Phi(\theta_0)=e^{-R}$. For example, $R=9.2$ means that the mix-norm dropped by a factor of
  $10^4$. A difference of 1 in $R$ is a factor $e\approx2.7$ in the final mix-norm.

## Strategies

| strategy | what it does | simulations per decision |
|---|---|---|
| **PPO** (this work) | feedback policy $\pi(\varphi\mid\theta_k)$, learned by reinforcement learning on random smooth initial fields | none |
| single shear | the same horizontal shear with phase 0 at every step | none |
| alternating, phase 0 | the classical sine flow | none |
| random phase | independent phases, uniformly random among the 8 values: Pierrehumbert's random sine flow | none |
| instantaneous optimum $\psi$ | the phase that maximises the instantaneous decay rate of $\Phi$ (a local-in-time optimum) | none (closed formula) |
| greedy lookahead | tries all 8 phases and keeps the best one-step result | 8 |
| beam search, width 64 | keeps the 64 best partial sequences after each step: an approximate optimum | 512 |
| exhaustive search | tries all $8^K$ phase sequences: the exact optimum, feasible for $K=6$ | all $8^K$ sequences |

## 1. Training

Training took 600 iterations of 64 episodes (38,400 episodes) and 11 minutes. The mean training return rose from
6.66 to 9.00.

![learning curve](figures/learning_curve.png)

## 2. Test set: 100 random initial fields not used in training

| strategy | return $R$ (mean ± std) | $\Phi(\theta_{20})/\Phi(\theta_0)$, geometric mean |
|---|---|---|
| greedy lookahead | 9.63 ± 0.31 | $6.6\times10^{-5}$ |
| **PPO** | **9.03 ± 0.32** | $1.2\times10^{-4}$ |
| instantaneous optimum $\psi$ | 7.31 ± 0.45 | $6.7\times10^{-4}$ |
| random phase | 6.58 ± 0.43 | $1.4\times10^{-3}$ |
| alternating, phase 0 | 3.12 ± 0.40 | $4.4\times10^{-2}$ |
| single shear | 1.38 ± 0.50 | $2.5\times10^{-1}$ |

![mixing on the test set](figures/mixing_test_set.png)

On the logarithmic scale every curve is close to a straight line. Every strategy therefore mixes exponentially
fast, at a rate that depends on the strategy.

**Distance to the optimum.** For each of the first 20 test fields, beam search computes an approximately optimal
phase sequence. The last column places each strategy on a scale from random phases (0%) to beam search (100%).

| strategy | $R$ on 20 fields | share of the gap random → beam search |
|---|---|---|
| beam search, width 64 | 10.67 ± 0.21 | 100% |
| greedy lookahead | 9.59 ± 0.33 | 73% |
| **PPO** | **9.03 ± 0.29** | **60%** |
| instantaneous optimum $\psi$ | 7.30 ± 0.36 | 17% |
| random phase | 6.60 ± 0.37 | 0% |

The final mix-norm of beam search is $e^{10.67-9.03}\approx5$ times smaller than that of PPO. For greedy
lookahead the factor is about 1.8. Unlike these two methods, PPO does not simulate the flow when it acts: one
decision costs one small forward pass.

**What the policy learned.** PPO chooses phases within 90° of $\psi$, mostly $\psi$ itself and $\psi\pm45°$. The
greedy lookahead uses all eight phases.

![relative phases](figures/phase_histogram.png)

![PPO and random phases on the same field](figures/snapshots_ppo_vs_random.png)

## 3. Initial values from the literature ($K=20$)

PPO was trained only on random fields and was not retrained for these.

| $\theta_0$ | used by |
|---|---|
| $\sin 2\pi x$ | Lin, Thiffeault & Doering (2011), as $\sin x$ on $[0,2\pi)^2$ |
| $\sin 2\pi y$ | Konishi, Inubushi & Goto (2022), on the benchmark flows of Mathew et al. (2007) |
| two halves, $\pm1$ | Bressan (2003); Gubanov & Cortelezzi (2010, "vertical"); Cheng et al. (2023) |
| envelope: $\pm1$ on the four triangles cut out by the diagonals | Gubanov & Cortelezzi (2010) |
| a drop of radius 0.2 | |

Jumps are smoothed over a width of 0.03, which is two grid cells.

| return $R$, $K=20$ | $\sin 2\pi x$ | $\sin 2\pi y$ | two halves | envelope | a drop |
|---|---|---|---|---|---|
| beam search, width 64 | 10.21 | 9.68 | 11.09 | 10.17 | 10.70 |
| greedy lookahead | 10.19 | 9.68 | 11.09 | 9.47 | 9.46 |
| **PPO** | **9.96** | **9.13** | **9.85** | **8.72** | **8.80** |
| random phase (mean of 100 runs) | 6.86 | 6.65 | 6.97 | 6.76 | 6.74 |
| instantaneous optimum $\psi$ | 4.55 | 4.42 | 4.60 | 7.16 | 6.50 |
| alternating, phase 0 (sine flow)\* | 3.18 | 3.13 | 3.29 | 3.22 | 4.55 |
| single shear\* | 3.69 | 0.39 | 3.70 | 0.76 | 0.91 |
| PPO: share of the gap random → beam search | 92% | 82% | 70% | 57% | 52% |

\* These two rows are not in the notebook. Both strategies use no training and no randomness, so they were
computed afterwards with the same code. The other deterministic rows, recomputed the same way, agree with the
notebook to every digit shown.

* PPO carries over to these fields, although they are unlike its training data. It closes 52–92% of the gap and
  is always far above random phases, $\psi$ and the fixed sine flow.
* For $\sin 2\pi x$, $\sin 2\pi y$ and two halves the greedy lookahead already reaches the beam-search value. For
  the envelope and the drop, planning ahead gains 0.70 and 1.24, which makes the final mix-norm 2.0 and 3.5 times
  smaller.
* $\psi$ beats random phases on random fields (7.31 against 6.58) but loses to them on four of these five fields.
  The loss exceeds 2 on the three fields that are invariant under translations in one direction ($\sin 2\pi x$,
  $\sin 2\pi y$, two halves).

![classical initial values under PPO](figures/classical_initial_values.png)

## 4. The exact optimum for a short horizon ($K=6$)

For $K=20$ there are $8^{20}\approx10^{18}$ phase sequences. For $K=6$ all $8^6=262{,}144$ of them can be tried,
which took about 95 s per initial value on Colab.

| return $R$, $K=6$ | $\sin 2\pi x$ | $\sin 2\pi y$ | two halves | envelope | a drop |
|---|---|---|---|---|---|
| exact optimum | 3.1817 | 2.7621 | 3.2878 | 2.9937 | 3.0965 |
| beam search, width 64 | 3.1817 | 2.7621 | 3.2878 | 2.9937 | 3.0965 |
| greedy lookahead | 3.1817 | 2.7621 | 3.2878 | 2.9937 | 2.8825 |
| optimal phases, relative to $\psi$, in units of 45° | 1 0 6 4 7 4 | 0 1 4 6 4 7 | 1 0 6 4 7 4 | 2 2 5 7 1 2 | 0 3 6 0 5 0 |

Beam search finds the exact optimum for all five initial values. The greedy lookahead finds it for four of them;
for the drop its final mix-norm is $e^{0.214}\approx1.24$ times the optimal one. $\sin 2\pi x$ and two halves have
the same optimal sequence. The PPO policy was trained for $K=20$, so it is not part of this comparison.

## 5. Comparison with the literature

The numbers in the papers below cannot simply be placed next to ours. A final mix-norm depends on the initial
value, on the admissible flows and their strength, on the time horizon, on the diffusivity and on the norm, and
each paper differs from our setting in at least two of these. The table lists the settings. The paragraphs after
it compare what can be compared: results for the same flows or the same initial values, and the qualitative
conclusions.

| work | flows | constraint | diffusion | horizon | measure of mixing | initial values | method |
|---|---|---|---|---|---|---|---|
| **this work** | alternating sine shears, 8 phases | amplitude 1 | $\kappa=10^{-3}$ | $T=10$ ($20\times0.5$) | $\Vert\cdot\Vert_{\dot H^{-1}}$ | random fields; the 5 above | PPO; search; exact optimum for $K=6$ |
| Pierrehumbert (1994); Blumenthal, Coti Zelati & Gvalani (2023) | alternating sine shears, uniformly random phases | fixed amplitude | none in the theorem | $t\to\infty$ | mixing rate | all | model; proof |
| Gubanov & Cortelezzi (2010) | the same sine flow; switching order and shifts optimised | maximal speed 1 | none | $T_f=6$, switching time $0.1$–$1.3$ | mix-norm of Mathew et al. (2005) | "vertical" (two halves), envelope | one-step optimisation |
| Cheng, Rajasekaran, Wong & Zlatoš (2023) | alternating shears with a tent ("wedge") profile; fixed or random shifts and times | maximal speed 1/2 | none | until mixing scale $2^{-10}$ | geometric mixing scale | two halves | simulation |
| Lin, Thiffeault & Doering (2011) | any incompressible flow | fixed energy or fixed power | none | | $\Vert\cdot\Vert_{\dot H^{-1}}$ | $\sin x$ on $[0,2\pi)^2$ | local-in-time optimum; bounds |
| Mathew et al. (2007); Konishi, Inubushi & Goto (2022) | time-dependent combination of two cellular flows | fixed action, $E=1.25$ | none (Konishi et al. also $\mathrm{Pe}=10^2$–$10^4$) | $t\in[0,1]$ (Konishi et al.) | mix-norm; $\Vert\cdot\Vert^2_{H^{-1/2}}$ (Konishi et al.) | $\sin 2\pi y$ (Konishi et al.) | optimal control; deep Q-learning |
| Bressan (2003) | any incompressible flow | $\int\Vert\nabla u\Vert_{L^1}\,dt$ | none | | mixing scale | two halves | conjecture |

**Random phases: Pierrehumbert (1994); Blumenthal, Coti Zelati & Gvalani (2023).** The "random phase" strategy is
Pierrehumbert's random sine flow, with the phases drawn from our 8 values instead of from $[0,2\pi)$. Blumenthal,
Coti Zelati and Gvalani proved that this flow mixes exponentially fast. In our runs its mix-norm indeed decays
along a straight line on the logarithmic scale; on the test set it drops on average by a factor
$e^{6.58}\approx720$ in 20 steps. Because it is the natural reference without control, the tables measure the
other strategies against it.

**Fixed phases, the sine flow: Gubanov & Cortelezzi (2010); Cheng et al. (2023).** Gubanov and Cortelezzi use the
same sine flow as we do: $(\sin 2\pi y,0)$ and $(0,\sin 2\pi x)$ with maximal speed 1 on the unit torus. Two of
their initial values are ours: "vertical", which is two halves, and the envelope. Their setting differs in four
ways: no diffusion, the mix-norm of Mathew et al., final time $T_f=6$, and switching times from 0.1 to 1.3. They
report that the periodic sine flow performs poorly and erratically. At small switching times this is because
islands of regular motion survive, and the flow reaches their target only for switching times between 0.82 and
0.98 (vertical configuration). Our switching time 0.5 lies outside that band, and here too the fixed phase does
poorly. With phase 0 at every step, $R$ is 3.13–4.55 on the classical fields and 3.12 on the test set. Random
phases give 6.65–6.97 and 6.58.

Cheng, Rajasekaran, Wong and Zlatoš study alternating shears with a piecewise-linear "wedge" profile instead of a
sine, without diffusion, starting from two halves. They measure the geometric mixing scale. They observe
exponential mixing except for short flow times; the fastest rates, about 0.40 halvings of the mixing scale per unit
time, occur for fixed shifts with $\tau=3$ or 4. Randomising the shifts slightly lowers the rate. For sine shears
with $\tau=0.5$ we find the opposite: random phases instead of a fixed phase raise $R$ on two halves from 3.29 to
6.97, which makes the final mix-norm 40 times smaller. This does not contradict their results. They stress that
sine shears have flat parts and need their own simulations, and they suggest that randomising may help only when
the switching is too frequent. Our data point fits that picture. Their rates and ours are not compared directly,
because they measure a geometric mixing scale without diffusion and we measure the $\dot H^{-1}$ norm with
diffusion.

**Optimised phases and short horizons: Cortelezzi, Adrover & Giona (2008); Gubanov & Cortelezzi (2010).**
Gubanov and Cortelezzi's "space-optimised" mixer keeps the alternation of directions. Before each step it chooses
the shift that minimises the mix-norm after that step. This is our greedy lookahead, with a continuous shift
instead of 8 phases. They find that it brings the mix-norm close to their target for switching times from 0.5 to
1.3. It also makes the result much less sensitive to the initial geometry: 23.2% instead of 85.6% for the
periodic sine flow, where the sensitivity is the relative difference between the two configurations, maximised
over the switching time. At our switching time 0.5, the greedy choice raises $R$ from 3.29 to 11.09 for two
halves and from 3.22 to 9.47 for the envelope. In our measure the two shapes still differ under the greedy choice
(final mix-norms differ by a factor $e^{1.62}\approx5$); beam search reduces the difference in $R$ from 1.62 to
0.92.

Cortelezzi, Adrover and Giona found that the mix-norm, as a function of the stirring protocol, has many local
minima of nearly the same value, and that protocols optimised over short horizons, although sub-optimal, are
nearly as efficient as the optimal one. Our exhaustive search shows the same for $K=6$: the one-step greedy
choice is exactly optimal for four of the five initial values, and beam search finds the optimum for all five. Over 20 steps
planning pays off more. On random fields the greedy lookahead reaches 73% of the gap between random phases and
beam search, and for the envelope and the drop beam search improves on it by 0.70 and 1.24.

**Local-in-time optimal stirring: Lin, Thiffeault & Doering (2011).** Lin, Thiffeault and Doering construct, among
all incompressible flows of given energy or power, the flow that maximises the instantaneous decay rate of the
$\dot H^{-1}$ norm. For $\theta_0=\sin x$ on $[0,2\pi)^2$, which is our $\sin 2\pi x$, and fixed power they observe
robust exponential decay. They note that this local-in-time strategy is not claimed to be optimal. Our $\psi$ is
the same principle restricted to our flows. Here the local rule is weak. On random fields it reaches only 17% of
the gap between random phases and beam search. On $\sin 2\pi x$ it gives $R=4.55$, below random phases (6.86).
PPO, trained for the whole horizon, reaches 9.96 there, a final mix-norm $e^{5.41}\approx220$ times smaller, and
beam search reaches 10.21. In our setting this measures how much is lost by optimising locally in time instead of
over the whole horizon.

Lin, Thiffeault and Doering also give a limit for pure transport: if the strain rate is at most $\gamma$, then
$\Phi(\theta(t))\ge\Phi(\theta_0)e^{-\gamma t}$. For our shears $\gamma=\pi$, which would allow up to
$R=\pi T\approx31$ at $T=10$. The estimate does not cover diffusion, which can only speed up the decay. Even so,
the best value found here, 11.09, is about a third of it.

**Optimal control and reinforcement learning with cellular flows: Mathew et al. (2007); Konishi, Inubushi & Goto
(2022).** Mathew et al. optimise, over the whole time interval, the time-dependent coefficients of two cellular flows
under a fixed action. They find that optimal aperiodic inputs beat sinusoidal inputs of the same energy.
Konishi et al. treat this benchmark with deep Q-learning, starting from $\sin 2\pi y$. Their mixer reaches a
mix-variance $\Phi(t=1)=\Vert c\Vert^2_{H^{-1/2}}$ between $3\times10^{-3}$ and $4\times10^{-3}$, below the value
$\approx6\times10^{-3}$ they quote for Mathew et al.'s method. It mixes exponentially fast in the later stage. A
mixer trained without diffusion still works at $\mathrm{Pe}=100$, whereas one trained at $\mathrm{Pe}=100$ fails
in the later stage without diffusion. These values concern other flows, a time horizon of 1 instead of 10, and
another norm, so they cannot be set against our returns. Three conclusions carry over:

1. As in Konishi et al., a policy learned without a model of the flow mixes exponentially fast.
2. Their learned mixer outperformed the optimal-control reference. Ours beats every rule that does not
   simulate the flow (fixed, random, $\psi$), but not the greedy lookahead or beam search, which simulate the flow
   before every decision.
3. They test transfer to other Péclet numbers, and we test transfer to other initial values. On their initial
   value $\sin 2\pi y$, our policy, trained only on random fields, reaches $R=9.13$, against 9.68 for beam search
   and 6.65 for random phases.

**Lower bounds: Bressan (2003); Crippa & De Lellis (2008); Yao & Zlatoš (2017).** For two halves, Bressan
conjectured that mixing to scale $\varepsilon$ costs at least $C\lvert\log\varepsilon\rvert$, measured by
$\int\Vert\nabla u\Vert_{L^1}\,dt$. Crippa and De Lellis proved the analogous estimate with $L^p$, $p>1$, in place
of $L^1$. For pure transport, flows with bounded gradient can therefore mix at most exponentially fast, and Yao and
Zlatoš showed that exponential rates are attained. Our shears have bounded gradient,
$\Vert\nabla u\Vert_{L^\infty}=2\pi$. All strategies here show exponential decay of $\Phi$ and differ only in the
rate. For two halves the average rates $R/T$ per unit time are 0.329 for the fixed sine flow, 0.697 for random
phases, 0.985 for PPO and 1.109 for the greedy lookahead and beam search.

## 6. How reliable these numbers are

* **One training run.** PPO was trained with a single seed. The same notebook, run earlier on another machine,
  gave 9.05 ± 0.32 on the test set (here 9.03 ± 0.32). Its values on the classical fields differ from these by up
  to 0.3, for example 9.69 instead of 9.96 for $\sin 2\pi x$. The reason is that rounding differences between
  machines change the course of training. Differences between PPO and another strategy that are larger than about
  0.3 are therefore meaningful, and smaller ones are not. Training several seeds would give a mean and a spread.
* **Everything else is deterministic.** Random phases use fixed random seeds. These values reproduce to every digit
  shown on any machine.
* **Discretisation.** The solver's error is about $10^{-4}$ per step (see the main README). This is far below the
  differences discussed here.

## Files

| file | content |
|---|---|
| `README.md` | this page |
| `ppo_training_run.ipynb` | the Colab notebook with all its outputs: code, training log, tables, figures |
| `figures/` | the figures on this page, taken from the notebook |

## References

* A. Blumenthal, M. Coti Zelati, R. S. Gvalani, *Exponential mixing for random dynamical systems and an example of
  Pierrehumbert*, Ann. Probab. 51 (2023), 1559–1601.
* A. Bressan, *A lemma and a conjecture on the cost of rearrangements*, Rend. Sem. Mat. Univ. Padova 110 (2003),
  97–102.
* L.-T. Cheng, F. Rajasekaran, K. Y. J. Wong, A. Zlatoš, *Numerical evidence of exponential mixing by alternating
  shear flows*, Commun. Math. Sci. (2023); arXiv:2111.00093.
* L. Cortelezzi, A. Adrover, M. Giona, *Feasibility, efficiency and transportability of short-horizon optimal
  mixing protocols*, J. Fluid Mech. 597 (2008), 199–231.
* G. Crippa, C. De Lellis, *Estimates and regularity results for the DiPerna–Lions flow*, J. Reine Angew. Math. 616
  (2008), 15–46.
* O. Gubanov, L. Cortelezzi, *Towards the design of an optimal mixer*, J. Fluid Mech. 651 (2010), 27–53.
* M. Konishi, M. Inubushi, S. Goto, *Fluid mixing optimization with reinforcement learning*, Sci. Rep. 12 (2022),
  doi:10.1038/s41598-022-18037-7.
* Z. Lin, J.-L. Thiffeault, C. R. Doering, *Optimal stirring strategies for passive scalar mixing*, J. Fluid Mech.
  675 (2011), 465–476.
* G. Mathew, I. Mezić, L. Petzold, *A multiscale measure for mixing*, Physica D 211 (2005), 23–46.
* G. Mathew, I. Mezić, S. Grivopoulos, U. Vaidya, L. Petzold, *Optimal control of mixing in Stokes fluid flows*,
  J. Fluid Mech. 580 (2007), 261–281.
* R. T. Pierrehumbert, *Tracer microstructure in the large-eddy dominated regime*, Chaos Solitons Fractals 4 (1994),
  1091–1110.
* J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, *Proximal policy optimization algorithms*,
  arXiv:1707.06347 (2017).
* Y. Yao, A. Zlatoš, *Mixing and un-mixing by incompressible flows*, J. Eur. Math. Soc. 19 (2017), 1911–1948.
