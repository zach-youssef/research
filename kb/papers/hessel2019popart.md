---
id: hessel2019popart
title: Multi-task Deep Reinforcement Learning with PopArt
authors: [Matteo Hessel, Hubert Soyer, Lasse Espeholt, Wojciech Czarnecki, Simon Schmitt, Hado van Hasselt]
year: 2019
venue: AAAI 2019 (read as arXiv v1)
url: https://arxiv.org/abs/1809.04474
arxiv: 1809.04474
doi:
pdf_sha256: 909a80cf8cb7208d74c6ae2fe2ef57d19962899306c0d65f62f7d70bec6892f6
tags: [popart, reward-normalisation, multi-task, atari, dmlab-30, impala, v-trace, actor-critic, population-based-training]
area: rl-algorithms
area2: game-agents
status: read
read: 2026-12-05
---

# Multi-task Deep Reinforcement Learning with PopArt

<!-- Read: arXiv v1 (12 Sep 2018), all 12 pages with the appendix; reference lists skimmed. Venue:
the p. 1 copyright line (AAAI 2019). arXiv licence: nonexclusive-distrib 1.0; this note
paraphrases. -->

## TL;DR

Adds per-task PopArt value normalisation to multi-task IMPALA so tasks with different return
scales weigh alike. One policy for all 57 Atari games reaches 110.7% median human-normalised
score (IMPALA 59.7%) with random starts; DMLab-30 test mean capped score rises to 72.8%.

## Problem

In parallel multi-task RL the size of a task's updates grows with its return scale, which depends
on reward magnitude, reward sparsity and the agent's own competence, all non-stationary. So some
tasks distract the learner from others; reward clipping changes the objective and does not remove
the effect (pp. 1-2).

## Method

- One policy over a shared action space, not given the task index; values use the task index at
  training time only (pp. 2-3).
- IMPALA: CPU actors send rollouts to a single GPU learner; V-trace targets for values
  G^v and policy targets G^pi = R_{t+1} + gamma * G^v_{t+1} (Eq. 3-4, pp. 2-3).
- One normalised value head per task, v_i(s) = sigma_i * n_i(s) + mu_i, n_i linear on the shared
  torso (Eq. 10, p. 3). mu_i and second moment nu_i are moving averages of G^v with decay beta;
  sigma_i = sqrt(nu_i - mu_i^2) (Eq. 6, p. 3).
- Value update uses (G^{v,i} - mu_i)/sigma_i - n_i; the policy gradient advantage is
  (G^{pi,i} - mu_i)/sigma_i - n_i. Only head i is updated by a task-i rollout; the policy is shared
  (Eq. 11-12, p. 3).
- When statistics change, head i's weights and bias are rescaled so unnormalised outputs are
  unchanged: w' = (sigma/sigma') w, b' = (sigma b + mu - mu')/sigma' (Eq. 13, p. 3).
- Order per update: actor-critic update, then statistics, then output-preserving rescale (p. 6).
- PBT tunes learning rate, entropy cost, RMSProp epsilon and, on Atari, max gradient norm (p. 6).
- Benchmarks: Atari-57 with and without reward clipping; DMLab-30 with a larger action set than
  original IMPALA's, because some levels could not be solved with the old one (p. 4, p. 11).
- No teacher or distillation is used; knowledge is shared through joint training only.

## Assumptions

- A1: all tasks are trained in parallel in simulation, with experience from every task flowing to one shared learner (p. 2, p. 7)
- A2: tasks share one discrete action space (p. 3, p. 11)
- A3: the task index is known at training time, to select value head and statistics, and is not given to the policy (pp. 2-3)
- A4: the agent is an IMPALA actor-critic with V-trace targets and the deep residual network of the appendix (pp. 2-3, p. 12)
- A5: hyperparameters are tuned by PBT with fitness mean human-normalised score capped at 100 (p. 6, p. 12)
- A6: Atari uses 84x84 grey frames, 4 stacked, 4 action repeats, max-pooling and life loss ending the episode (p. 11)
- A7: DMLab-30 uses the enlarged discrete action set (p. 5, p. 11)
- A8: training is on the order of 10 billion frames summed over tasks (Fig. 1, p. 5, Fig. 4, p. 6)

## Claims

- C1: Table 1, Atari-57 median human-normalised score with clipped training, random / human
  starts: IMPALA 59.7% / 28.5%, PopArt-IMPALA 110.7% / 101.5% [A1, A2, A3, A4, A5, A6, A8] (Table 1, p. 4)
- C2: Table 1, Atari-57 trained without reward clipping, random / human starts: IMPALA 0.3% / 1.0%,
  PopArt-IMPALA 107.0% / 93.7% [A1, A2, A3, A4, A5, A6, A8] (Table 1, p. 4)
- C3: PopArt-IMPALA performs almost the same with and without clipping, while IMPALA collapses to
  near 0 median without it [A1, A2, A3, A4, A5, A6, A8] (p. 4, Fig. 1, Fig. 2, p. 5)
- C4: Table 1, DMLab-30 mean capped human-normalised score, train / test: IMPALA 60.6% / 58.4%,
  PopArt-IMPALA 73.5% / 72.8% [A1, A2, A3, A4, A5, A7, A8] (Table 1, p. 4)
- C5: To the authors' knowledge, these are the first single agents (one policy, one set of weights)
  whose median human-normalised score across all 57 Atari games exceeds 100%
  [A1, A2, A3, A4, A5, A6, A8] (Abstract, p. 1, p. 4)
- C6: MultiHead-IMPALA (per-task value heads, no PopArt) does slightly worse than IMPALA with and
  without clipping, so the gain comes from the rescaling, not the added capacity
  [A1, A2, A3, A4, A5, A6, A8] (pp. 4-5, Fig. 1, Fig. 2, p. 5)
- C7: Learned statistics differ by orders of magnitude across games without clipping (shift above
  2500 on crazy_climber, never above 15 on bowling), and change by orders of magnitude during
  training on crazy_climber and qbert, following returns [A3, A4, A6] (p. 5, Fig. 3, p. 5)
- C8: One multi-task PopArt-IMPALA instance uses as many frames as 57 single-game DQN agents
  (57 x 200M = 1.14e10) and performs better [A1, A2, A4, A5, A6, A8] (p. 5)
- C9: On a cloud service it exceeds vanilla DQN's performance in 2.5 days with a smaller GPU
  footprint, despite large CPU needs [A1, A4, A6] (p. 5)
- C10: The enlarged DMLab action set makes IMPALA much better than the original action set, and
  PopArt-IMPALA beats it in all three PBT replications
  [A1, A2, A3, A4, A5, A7, A8] (p. 5, Fig. 4, p. 6)
- C11: With pixel control, PopArt-IMPALA matches plain PopArt-IMPALA's final DMLab-30 score with
  about 2B frames (instead of 10B), needing under 1/10 of the data to match this paper's IMPALA
  and 1/30 to match the originally published one, at very small extra compute
  [A1, A2, A3, A4, A5, A7] (p. 6, Fig. 5, p. 6)
- C12: Pixel control also improves plain IMPALA; Pixel-PopArt-IMPALA ends about 10 points above
  Pixel-IMPALA [A1, A2, A4, A5, A7] (p. 9, Fig. 7, p. 9)
- C13: On DMLab-30, final scores with a PBT population of 8 or 24 are very similar for IMPALA and
  PopArt-IMPALA (one 24-population run each), though with the original limited action set the
  authors saw larger differences [A1, A2, A4, A5, A7, A8] (p. 9, Fig. 6, p. 9)

## Implementation notes

- beta = 3e-4 (needed no tuning); sigma clipped to [1e-4, 1e6]; no gradient into mu or sigma; G^v
  averaged within each rollout, one statistics update per rollout in the batch (source: p. 6,
  Table 3, p. 11)
- Network: 3 residual sections of 16, 32, 32 channels, fully connected 256, LSTM 256 listed as
  DMLab only, linear value and policy heads; DMLab language: 20-d word embeddings, LSTM 64
  (source: Table 7, p. 12)
- Unroll 20 (Atari) or 100 (DMLab), discount 0.99, baseline weight 0.5, batch 32, RMSProp with
  momentum 0; Atari reward clipping [-1, 1] when used (source: Table 5, Table 6, p. 11)
- DMLab rewards rescaled by -0.3 min(tanh r, 0) + 5 max(tanh r, 0) (source: Table 4, p. 11)
- PBT population 24 (Atari), 8 (DMLab); entropy cost loguniform [5e-5, 1e-2], learning rate
  loguniform [5e-6, 5e-3], epsilon in {1e-1, 1e-3, 1e-5, 1e-7}, max grad norm uniform [10, 100];
  baselines tune the same (source: Table 8, Table 9, p. 12)
- Frame axes count one population member, summed over tasks (source: p. 4); the whole Atari
  population would then use about 24 x 1.14e10 frames (source: assumption)
- Evaluation: frozen final policy, 200 episodes per Atari game, 500 per DMLab level, no task
  information (source: p. 10)
- Initial mu = 0 and sigma = 1, and whether nu averages the squared rollout mean or the mean of
  squares, are not stated (source: assumption)
- Number of actors and GPU type are not stated here (source: assumption); see
  [[espeholt2018impala]] for the base setup

## Limitations / open questions

- Parallel multi-task learning is hard to do outside simulation (p. 7).
- Per-game Atari results are only a log-scale bar chart (clipped and unclipped PopArt, and one
  IMPALA), with no table of numbers (Fig. 8, p. 10). Read by eye, PopArt is not better on every
  game: clipped PopArt-IMPALA is clearly below IMPALA on skiing, qbert and frostbite, and
  somewhat below on hero. The text does not discuss per-game losses.
- Per-level DMLab results (Fig. 9, p. 10): by eye, PopArt takes psychlab_visual_search and
  psychlab_sequential_comparison from near 0 to roughly 75-100, but is below IMPALA on, for
  example, rooms_select_nonmatching_object.
- No single-game PopArt-IMPALA or IMPALA agent is trained, so the paper gives no multi-task
  against single-task comparison for this architecture; the DQN comparison (C8) changes algorithm
  and network too.
- The text's 110% (clipped) and 101% (unclipped) medians describe the training curves of Fig. 1
  and Fig. 2, while Table 1 is the end-of-training test (110.7% and 107.0% with random starts), so
  the unclipped gap is likely between two different measurements (reader's reading) (p. 4, Table 1,
  p. 4, Fig. 2, p. 5).
- Internal inconsistency: rollouts are said to have 100 interactions, but Table 6 lists unroll 20
  for Atari (p. 2, Table 6, p. 11).
- Internal inconsistency: the network is described with an LSTM, while Table 7 lists the LSTM as
  DMLab only (p. 2, Table 7, p. 12).
- Internal inconsistency: the pixel-control appendix speaks of a median score on DMLab-30, whose
  figure and metric are mean capped (p. 9, Fig. 7, p. 9).
- Open question: PBT fitness uses each game's human and random scores, a second form of per-task
  scaling that all compared agents share; how PopArt does without it is not tested.
- Open question: the effect at small network sizes is not studied.

## Related

- uses [[espeholt2018impala]]: agent architecture, V-trace and the baseline.
- related [[mnih2015human]]: the DQN experts used as the frame-budget and score comparison (p. 5).
- related [[rusu2016policy]]: distillation of experts, named as a candidate to combine with PopArt
  (p. 7).
- related [[parisotto2016actor]]: the same, for Actor-Mimic (p. 7).
- related [[schmitt2018kickstarting]]: the same, for kickstarting (p. 7).
- related [[teh2017distral]]: the same, for Distral (p. 7).
- extends [[vanhasselt2016magnitude]]: PopArt's statistics and output-preserving update, with one
  value head per task in an actor-critic (p. 3).
- uses [[jaderberg2017population]]: PBT tunes the agents' hyperparameters (p. 6).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
