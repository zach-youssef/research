---
id: teh2017distral
title: "Distral: Robust Multitask Reinforcement Learning"
authors: [Yee Whye Teh, Victor Bapst, Wojciech Marian Czarnecki, John Quan, James Kirkpatrick, Raia Hadsell, Nicolas Heess, Razvan Pascanu]
year: 2017
venue: NIPS 2017
url: https://arxiv.org/abs/1707.04175
arxiv: 1707.04175
doi:
pdf_sha256: 573f4e0d85eca7203866cf07e6b29e3757b4b9a2480e325b1a1eb4715f494881
tags: [distillation, policy-distillation, multi-task, kl-regularization, soft-q-learning, a3c, deepmind-lab, transfer]
area: rl-algorithms
area2: cross-domain-transfer
status: read
read: 2026-12-05
---

# Distral: Robust Multitask Reinforcement Learning

<!-- Read: arXiv v1 (13 Jul 2017), all 13 pages with appendices A-C. The PDF prints no venue; NIPS
2017 is from the reference lists of schmitt2018kickstarting and czarnecki2019distilling. arXiv
licence: nonexclusive-distrib 1.0; this note paraphrases. -->

## TL;DR

Trains per-task policies jointly with a shared "distilled" policy: each task policy is KL-tied to
it and it is fitted to their average behaviour. On DeepMind Lab maze and navigation sets this
beats A3C baselines; on laser tag it is not significantly better than single-task A3C.

## Problem

Multitask RL with shared parameters often learns no faster, or worse, than separate agents:
gradients interfere and tasks with different reward scales dominate (Abstract, Sec. 1, pp. 1-2).

## Method

- Joint objective over task policies π_i and distilled policy π_0: discounted return, minus
  `c_KL · KL(π_i || π_0)` per step, plus `c_Ent · entropy(π_i)`; written with
  `α = c_KL/(c_KL+c_Ent)`, `β = 1/(c_KL+c_Ent)`. `α/β · log π_0` acts as reward shaping
  (Eq. 1, Sec. 2.1, pp. 2-3).
- With π_0 fixed, tabular case: soft Q-learning, `π_i = π_0^α exp(β A_i)`; with π_i fixed, π_0 is
  a maximum-likelihood fit to the mixture of the task policies' discounted state-action
  distributions, i.e. distillation (Eq. 2-5, Sec. 2.2, p. 3).
- Deep case: optimise all jointly by actor-critic policy gradient. Two-column form: task logits
  `α h_θ0(a|s) + β f_θi(a|s)`, with h the distilled column (Eq. 6-8, Sec. 2.3, p. 4). The θ0
  gradient has the policy-gradient term plus a term pulling π_0 toward π_i, which vanishes at the
  average of the π_i (Eq. 9-10, pp. 4-5).
- Variants (Table 1, Fig. 2, App. A, pp. 5-6, p. 11): KL (α = 1) or KL+ent (α = 0.5), each 1- or
  2-column. Baselines (α = 0): A3C per task, one multitask A3C network, A3C 2-column.
- 3D setup: 3×84×84 RGB; each column 2 conv layers, 256-unit layer, LSTM; 32 workers per task,
  RMSProp, action repeat 4, unroll 20; learning rate annealed to a sixth; 9 settings of
  (1/β, learning rate) × 4 runs = 36 runs per algorithm (Sec. 4.2, App. B.2, pp. 6-7, pp. 11-12).
- Task sets: 8 mazes (fixed layouts, low variability), 4 procedural navigation/memory tasks
  (medium), 8 laser-tag levels (high) (Table 2, p. 11).

## Assumptions

- A1: All tasks share the state and action spaces; dynamics and rewards may differ (Sec. 2.1, p. 2)
- A2: Tasks are trained simultaneously, online, with their rewards (Sec. 2, p. 2)
- A3: Each task has its own policy, so the task identity is known when acting with π_i
  (reader's inference, Sec. 2.1, p. 2)
- A4: DeepMind Lab first-person partially observed tasks (maze, navigation, laser-tag sets) with
  same-architecture A3C-style columns (Sec. 4.2, App. B.2, pp. 6-7, p. 11)
- A5: Results are for the best of 9 hyperparameter settings per algorithm, chosen by area under
  the learning curve (Fig. 4, p. 8)
- A6: Small tabular two-room grid world with goal location varying by task (Sec. 4.1, p. 6)

## Claims

- C1: In the two-room grid world, Distral (soft Q-learning alternated with distillation) learns
  significantly faster and more stably than separate soft Q-learning per task, and π_0 learns to
  keep its direction in the corridor [A1, A2, A3, A6] (Sec. 4.1, Fig. 3, pp. 6-7)
- C2: On the 8 mazes, the Distral variants learn faster and finish higher than all three A3C
  baselines [A1, A2, A3, A4, A5] (Sec. 4.2, Fig. 4, p. 7, p. 8)
- C3: Two-column variants learn faster than the matching single-column ones on mazes
  [A1, A2, A3, A4, A5] (Sec. 4.2, p. 7)
- C4: KL-only variants learn faster but finish lower than KL+entropy ones, which the authors
  attribute to too little late exploration [A1, A2, A3, A4, A5] (Sec. 4.2, p. 7)
- C5: Multitask A3C and 2-column A3C are unstable (some runs fail or degrade); Distral is more
  stable and more robust to hyperparameters over 36 runs, KL+ent 2-column most
  [A1, A2, A4] (Sec. 4.2, Fig. 4, p. 7, p. 8)
- C6: On mazes the 2-column variants give the best shared policy π_0, KL variants give better π_0
  than KL+ent ones, and Distral is more stable than multitask A3C
  [A1, A2, A4, A5] (Sec. 4.2, Fig. 4, p. 7, p. 8)
- C7: On the 4 navigation tasks Distral again finishes better and more stably, the two 2-column
  variants on top [A1, A2, A3, A4, A5] (Sec. 4.2, Fig. 4, p. 7, p. 8)
- C8: On the 8 laser-tag levels the best baseline is independent A3C per task; Distral is not
  significantly better than it but clearly beats multitask A3C; single-column variants do better,
  especially early [A1, A2, A3, A4, A5] (Sec. 4.2, Fig. 4, pp. 7-8)
- C9: Without the KL regularisation the stability of learning suffers significantly
  [A1, A2, A4] (Sec. 2.3, p. 5)
- C10: Without the extra entropy term (α = 1), π_0 and π_i can converge together and the task
  policy turns greedy, which can stop exploration of harder tasks once an easy one is solved
  (argument, not isolated experimentally) [A1, A2] (Sec. 2.2, pp. 3-4)

## Implementation notes

- 1/β ∈ {3e-4, 1e-3, 3e-3}, initial learning rate ∈ {2e-4, 4e-4, 8e-4}; N = 4e8 environment steps
  per task (mazes, navigation), 6.6e8 (laser tag) (source: App. B.2, pp. 11-12).
- The networks output β·A directly, so task logits are `α h + f` (source: App. B.2, Eq. 11-12,
  p. 12).
- An L2 term with coefficient 0.005 also ties the per-task value estimates (source: App. B.2,
  p. 12).
- Grid world: step −0.1, wall −0.5, goal +1; learning rate 0.1, γ 0.95, β = 5, pseudocount 1 per
  action in π_0 (source: App. B.1, p. 11).
- Discount for the 3D tasks and conv filter sizes are not given; A3C defaults (source:
  assumption, from App. B.2, p. 11 citing the A3C paper).
- Navigation and laser-tag scores are normalised by the best standard A3C per task (source:
  App. B.2, p. 12).

## Limitations / open questions

- All curves; no tables of final scores (Fig. 4-7, p. 8, pp. 12-13).
- No student smaller than the task policies and no inference cost; the 2-column task policy needs
  both columns when acting (reader's inference, Eq. 8, p. 4).
- π_0 is never fine-tuned or tested on a held-out task in the 3D experiments (reader's
  observation, Sec. 4.2, pp. 6-8).
- Reader's reading of the navigation plots: for the shared policy, multitask A3C is best or level
  on tasks 1 and 4, and 1-column KL beats the 2-column variants on task 1; on task 4 multitask A3C
  also has the best task score (Fig. 6, p. 13).
- π_0 results are not computed for laser tag (Fig. 7, p. 13).
- Fig. 5's caption says navigation suite, but its 8 tasks are the mazes (Fig. 5, Table 2,
  pp. 11-12).
- Future work: multiple or latent-variable distilled policies, sequential tasks, adaptive KL and
  entropy costs (Sec. 5, p. 8).

## Related

- related [[mnih2015human]]: DQN, cited as a key deep RL result (Sec. 1, p. 1).
- related [[hinton2014distilling]]: the sense of distillation used for the shared policy
  (Sec. 2, p. 2).
- related [[rusu2016policy]]: supervised multitask distillation; Distral instead feeds the
  distilled policy back into task learning (Sec. 2.2, p. 3).
- related [[parisotto2016actor]]: the other such prior work (Sec. 2.2, p. 3).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
