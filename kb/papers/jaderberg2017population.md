---
id: jaderberg2017population
title: Population Based Training of Neural Networks
authors: [Max Jaderberg, Valentin Dalibard, Simon Osindero, Wojciech M. Czarnecki, Jeff Donahue, Ali Razavi, Oriol Vinyals, Tim Green, Iain Dunning, Karen Simonyan, Chrisantha Fernando, Koray Kavukcuoglu]
year: 2017
venue: arXiv preprint (read as arXiv v2)
url: https://arxiv.org/abs/1711.09846
arxiv: 1711.09846
doi:
pdf_sha256: 47db40f95ba20505e8557252bd53d6d9c9a98b8c34f8e92b6db30d59ca993e93
tags: [population-based-training, hyperparameter-optimisation, schedules, a3c, unreal, feudal-networks, atari, gan]
area: rl-algorithms
area2:
status: read
read: 2026-12-05
---

# Population Based Training of Neural Networks

## TL;DR

Trains a population in parallel; weak members copy a better member's weights and hyperparameters
(exploit), then perturb them (explore), yielding hyperparameter schedules. It beats equal-size
random search on RL (DM Lab, Atari, StarCraft II), machine translation and GANs.

## Problem

Parallel search (grid, random) spends compute on poor runs and keeps hyperparameters fixed;
sequential optimisation (hand tuning, Bayesian) needs several full runs in series. In RL the best
hyperparameters may change during training (pp. 1-2).

## Method

- N models with different hyperparameters h train in parallel and asynchronously: step (gradient
  update given h), eval (the metric Q wanted, which need not be differentiable or equal the loss),
  and when ready, exploit then explore; return the best member (Eq. 1-4, p. 4; Alg. 1, p. 5).
  Explore and a re-evaluation run only if exploit changed the weights (Alg. 1, p. 5).
- Only performance, weights and hyperparameters are shared; no central orchestrator or
  synchronisation (pp. 5-6). In practice: a key-value store or filesystem of checkpoints (p. 18).
- Semi-serial or partially synchronous execution (advance all members a fixed number of steps,
  then exploit/explore) is suggested for preemptible machines, not evaluated (p. 18).
- Exploit: t-test selection (sample another agent uniformly; copy weights and hyperparameters if
  its last 10 episodic rewards have a higher mean and pass Welch's t-test); truncation selection
  (a bottom-20% agent copies a uniformly sampled top-20% agent); binary tournament (copy a random
  other member if it scores better; used for GANs) (p. 7, p. 12).
- Explore: perturb (each hyperparameter independently times 1.2 or 0.8) or resample from the
  prior with some probability (p. 7).
- RL: members are distributed A3C-style agents, population 10-80; eval is the last 10 training
  episodes' reward; ready after between 1e6 and 1e7 agent steps since last ready; RMSProp (p. 7).
- RL hyperparameters: UNREAL on DM Lab: learning rate, entropy cost, unroll length; FuN on Atari:
  learning rate, entropy cost, intrinsic reward cost; A3C on StarCraft II: learning rate (p. 7).
- Machine translation: 32 single-GPU Transformers, 4e5 steps, eval BLEU on newstest2012, ready
  every 2e3 steps, t-test, perturb 1.2/0.8; learning rate and three dropout rates (pp. 9-10).
- GAN: 45 WGAN-GP models, 1e6 steps, 5 discriminator updates per generator update, eval CIFAR
  Inception score, ready every 5e3 steps, perturb 2.0/0.5, both learning rates; exploit copies
  hyperparameters, generator and discriminator (pp. 11-12).

**Atari per game** (Table 1, p. 18): best member at the end, mean over 3 replicas, ± as printed.
FuN is the random-search baseline. PBT is higher in 14 of 16 cells; it is lower for Amidar and
Ms. Pac-Man at population 10 (reader's recount).

| Game | 10: FuN / PBT | 20: FuN / PBT | 40: FuN / PBT | 80: FuN / PBT |
|---|---|---|---|---|
| amidar | 1742±174 / 1511±400 | 1645±158 / 2454±160 | 1947±80 / 2752±81 | 2055±113 / 3018±269 |
| gravitar | 3970±145 / 4110±225 | 3884±362 / 4202±113 | 4018±180 / 4481±540 | 4279±161 / 5386±306 |
| ms-pacman | 5635±656 / 5509±589 | 5280±349 / 5714±347 | 6177±402 / 8124±392 | 6506±354 / 9001±711 |
| enduro | 1838±37 / 1958±81 | 1881±63 / 2213±6 | 2079±9 / 2228±77 | 2166±34 / 2292±16 |

## Assumptions

- A1: many models (here 10 to 80) can train in parallel, with total compute scaling with the population (p. 7, Fig. 3, p. 7)
- A2: members can read each other's performance, weights and hyperparameters through shared storage (pp. 5-6, p. 18)
- A3: an evaluation of the metric of interest is available periodically during training (p. 4, p. 7)
- A4: members share an architecture so weights can be copied between them (reader's inference, p. 5)
- A5: the interval between exploit/explore steps is long enough for significant gradient learning after a change (p. 5)
- A6: the comparison baseline is random search with the same number of workers and training steps (p. 8, Fig. 3, p. 7)
- A7: RL members are distributed A3C-style actor-critic agents, evaluated on their last 10 training episodes (p. 7)
- A8: the DM Lab ablation setting is population 20 on 4 levels (emstm_non_match, emstm_watermaze,
  lt_horse_shoe_color, nav_maze_random_goal_01) (reader's inference, Table 2, p. 19, Fig. 5c, p. 9)

## Claims

- C1: PBT needs only the wall-clock time of one training run, no sequential runs, and can use less
  compute than naive random or grid search [A1, A2] (p. 2)
- C2: On DM Lab, UNREAL with PBT (population 40) reaches 106% human-normalised score against 93%
  for random search, best member, averaged over 15 levels (see Limitations on Table 2) [A1, A2, A3, A4, A5, A6, A7] (Fig. 3, p. 7, p. 8)
- C3: On 4 Atari games (Amidar, Gravitar, Ms. Pac-Man, Enduro), FuN with PBT (population 80) raises
  mean human-normalised score from 147% to 181%; Ms. Pac-Man goes from 6506 to 9001 [A1, A2, A3,
  A4, A5, A6, A7] (Fig. 3, p. 7, p. 9, Table 1, p. 18)
- C4: On 6 StarCraft II mini-games, A3C with PBT (population 30) reaches 39% of human score against
  36% [A1, A2, A3, A4, A5, A6, A7] (Fig. 3, p. 7, p. 9)
- C5: In Atari, improvement over the equal-size random-search baseline is 0.99, 1.21, 1.23 and 1.30
  times for populations 10, 20, 40 and 80 [A1, A2, A3, A4, A5, A6, A7] (Fig. 5a, p. 9)
- C6: Populations of 10 or fewer tend to have higher variance and poorer results; 20-40 suffice for
  strong consistent gains, with diminishing returns above [A1, A2, A3, A4, A5, A6] (pp. 12-13, Fig. 5a, p. 9)
- C7: Truncation selection beats binary tournament for GANs (1.08 against 1.05 over baseline);
  preliminary FuN Atari runs behaved similarly [A1, A2, A3, A4, A5, A6] (p. 13, Fig. 5b, p. 9)
- C8: On DM Lab UNREAL (population 20, 4 levels; reader's match of Fig. 5c to the Pop = 20 rows
  of Table 2), PBT over hyperparameters only gives 0.75 times the baseline, over weights only 1.04,
  over both 1.22 [A1, A2, A3, A4, A5, A6, A7, A8] (p. 13, Fig. 5c, p. 9, Table 2, p. 19)
- C9: Training DM Lab UNREAL with the final hyperparameters PBT found (labelled top 3) gives 0.75
  against 1.22 for adaptive PBT: the schedule matters, not just good values. The paper does not
  state this ablation's population or levels; its 1.22 equals the population-20 bar of Fig. 5c
  (reader's inference) [A1, A2, A3, A4, A5, A6, A7, A8] (p. 13, Fig. 5d, p. 9)
- C10: PBT discovers schedules such as learning-rate decay and, on DM Lab nav_maze_random_goal_01,
  growing unroll length [A1, A2, A3, A4, A5, A7] (p. 8, Fig. 4, p. 8)
- C11: Copying weights spreads lucky exploration from one agent to the population [A1, A2, A4, A7]
  (pp. 8-9)
- C12: For English-to-German translation (small Transformer, 32 workers) PBT improves validation
  BLEU from 23.71 to 24.23 and test BLEU from 22.30 to 22.65 over the tuned baseline [A1, A2, A3,
  A4, A5, A6] (p. 10)
- C13: For CIFAR GANs PBT with truncation selection raises CIFAR Inception score from 6.38 to 6.80
  and ImageNet Inception score from 6.45 to 6.89 [A1, A2, A3, A4, A5, A6] (Table 4, p. 21)
- C14: All final agents in the GAN and Atari runs descend from a single initial member, though
  several lineages survive for long [A1, A2, A4] (p. 13, Fig. 6, p. 10)
- C15: On a two-worker toy quadratic, most of PBT's gain comes from exploitation; exploration adds
  a little [A2, A4] (Fig. 2, p. 6)

## Implementation notes

- Atari FuN setup: truncation selection and perturb; 2.5e8 agent steps per member (1e9
  environment frames with action repeat 4); discounts 0.95 worker, 0.99 manager; initial ranges as
  in [[vezhnevets2017feudal]] except intrinsic reward cost sampled in [0.25, 1] (source: p. 18)
- Compute at population 80: 80 x 1e9 = 8e10 frames per game per replica (source: assumption,
  computed from p. 18 and Fig. 3)
- DM Lab UNREAL: learning rate log-uniform [1e-5, 5e-3], entropy cost log-uniform [5e-4, 1e-2],
  unroll uniform 5-50, pixel control weight 0.1 (source: pp. 18-19)
- StarCraft II: feed-forward agents; learning rate "log-uniform" in [0, 0.001], which is ill-defined
  at 0; choose a positive lower bound (source: p. 19, the last part is an assumption)
- GAN: Adam beta1 0.5, beta2 0.999, eps 1e-8, batch 128; learning rates start in {1, 2, 5}e-4, 9
  settings x 5 seeds (source: p. 12, p. 19)
- Exploit/explore choice and exact ready interval for DM Lab and StarCraft II are not stated
  (source: assumption)
- Resample probability, t-test significance level, whether the 1.2 or 0.8 factor is drawn with
  equal odds, and actors or hardware per RL member are not stated (source: assumption)
- Whether optimiser state is copied with the weights is not stated (source: assumption)
- Licence: arXiv non-exclusive distribution licence 1.0; this note paraphrases only
  (source: https://arxiv.org/abs/1711.09846)

## Limitations / open questions

- PBT is greedy and can get stuck in local optima with too small a population (p. 2, p. 12).
- How exploit mechanisms differ needs further work (p. 13).
- In the Atari run, some explore steps late in training drop reward sharply against the parent
  (p. 13).
- The translation model is a small one with reduced batch, not state of the art (p. 10).
- Atari uses 4 games chosen because FuN's hierarchy gives particularly strong gains over a flat
  A3C agent on them (p. 18); no single-game
  comparison at equal total compute against one tuned run is given (reader's observation).
- Internal inconsistency: the 15 UNREAL / PBT-UNREAL rows at population 40 average about 134.6 and
  149.9 (reader's computation), not the 93% and 106% of the text; their medians are 92.7 and 115.3
  (Table 2, p. 19, p. 8).
- Internal inconsistency: baseline CIFAR Inception is 6.39 in the text and 6.38 in Table 4 (p. 12,
  Table 4, p. 21).
- Reader's check: Fig. 5a matches the mean over games of PBT/FuN ratios in Table 1 to within 0.01
  (Fig. 5a, p. 9, Table 1, p. 18).
- Reader's check: Fig. 5c matches the Pop = 20 rows of Table 2 (mean per-level ratios to UNREAL
  about 0.77, 1.04, 1.22 against 0.75, 1.04, 1.22) (Fig. 5c, p. 9, Table 2, p. 19).
- Open question: how PBT behaves for a distillation student on one game with a population of a few
  members; below 20 is where the paper reports weak results.

## Related

- uses [[vezhnevets2017feudal]]: the FuN agent optimised on Atari.
- uses [[vaswani2017attention]]: the Transformer optimised for translation.
- related [[czarnecki2018mixmatch]]: later work that uses PBT to move its policy-mixing weight.
- related [[hessel2019popart]]: later work that tunes its multi-task agents with PBT.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
