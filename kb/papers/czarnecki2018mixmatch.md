---
id: czarnecki2018mixmatch
title: Mix & Match – Agent Curricula for Reinforcement Learning
authors: [Wojciech Marian Czarnecki, Siddhant M. Jayakumar, Max Jaderberg, Leonard Hasenclever, Yee Whye Teh, Simon Osindero, Nicolas Heess, Razvan Pascanu]
year: 2018
venue: ICML 2018 (read as arXiv v1)
url: https://arxiv.org/abs/1806.01780
arxiv: 1806.01780
doi:
pdf_sha256: e30c56c1f8fae5324b9ec10d8ea0fe97bbff5f9682126c64da340186d624c714
tags: [curriculum, agent-curriculum, distillation, policy-mixing, population-based-training, impala, dmlab, multi-task]
area: rl-algorithms
area2: exploration
status: read
read: 2026-12-05
---

# Mix & Match – Agent Curricula for Reinforcement Learning

<!-- Read: arXiv v1 (5 Jun 2018), all 12 pages with appendices A-H; reference lists skimmed. Venue:
arXiv's comment ("ICML 2018"). arXiv licence: nonexclusive-distrib 1.0; this note paraphrases. -->

## TL;DR

Trains a hard-to-train target agent jointly with an easier one: acts with a mixture of their
policies, aligns them by KL, and lets population based training move the mixing weight to the
target. On DMLab it helps with large action spaces, FF-to-LSTM cores and a 3-task agent.

## Problem

Complex agents (large action spaces, richer architectures, one policy for several tasks) can be
slow or hard to train from scratch. Task curricula need control over the environment; the paper
proposes a curriculum over agents instead, trained online and end to end (Sec. 1, Sec. 2, pp. 1-2).

## Method

- Agents 1..K ordered by training complexity, possibly sharing parameters; the target is agent K.
  The control policy is the explicit mixture pi_mm = sum_i alpha_i pi_i; alpha should go from the
  simplest agent to the target during training (Sec. 3, Sec. 3.1, p. 3). Explicit mixing is used
  rather than sampling a policy, to reduce variance (Sec. 3.1, p. 3).
- Total loss: the RL loss on pi_mm plus lambda times a knowledge-transfer loss (Sec. 3, p. 3). For
  K = 2, alpha being the weight of agent 2: L_mm = (1 - alpha) / |S| * sum over trajectories and
  steps of KL(pi_1(.|s_t) || pi_2(.|s_t)), on trajectories from pi_mm; the 1 - alpha factor removes
  the term once control has switched (Eq. 1, p. 3). In practice only the current on-policy
  trajectory is used (Sec. 3.2, p. 4). Gradients flow into both policies, so the teacher is also
  pulled towards the student (App. C, pp. 9-10).
- No pretrained teacher: both agents are trained from scratch at the same time (Sec. 2, p. 2).
  Value functions are not distilled; the authors did not find it especially helpful (App. C, p. 10).
- alpha is set by hand schedule or, as in all experiments, by population based training (PBT)
  (Sec. 3.3, p. 4). Workers with significantly better performance are copied (weights and
  hyperparameters); alpha is perturbed by +-0.05 and clipped to [0, 1]. alpha starts near 0 and
  is not forced to reach 1 (Sec. 4, p. 4, App. B, p. 9).
- PBT's eval is the mixture's return when switching itself pays off; when the target is a
  constrained model with no clear gain from switching (multitask), eval is a separate evaluation
  of the agent with alpha_K = 1 (Sec. 3.4, p. 4).
- Learner: batched actor-critic with V-trace (IMPALA), 96x72 RGB, DeepMind Lab (Sec. 4, p. 4).
- Three setups (Fig. 2, p. 5): (a) action space, 9 actions guiding 756, sharing everything but the
  final linear layer (Sec. 4.1, p. 5); (b) core, a feed-forward linear projection to 256 units
  guiding an LSTM, sharing the CNN and policy/value projections, 540 actions (Sec. 4.2, p. 6);
  (c) multitask, per-task specialists (agent 1) and one central agent (agent 2), sharing the CNN
  but with separate LSTMs; each environment is controlled by a mixture of its specialist and the
  central policy (Sec. 4.3, p. 8, Fig. 2c).

## Assumptions

- A1: tasks are DeepMind Lab first-person levels with 96x72 RGB observations (Sec. 4, p. 4)
- A2: the agent is policy-based, trained with a batched actor-critic with V-trace correction (Sec. 4, p. 4)
- A3: alpha, learning rate and entropy cost are adapted online by PBT over a population of agents (Sec. 3.3, p. 4, App. B, p. 9)
- A4: the constituent agents are trained jointly, online, from scratch, and share parameters (Sec. 2, p. 2, Sec. 3, p. 2)
- A5: only two agents are mixed (K = 2) (Sec. 4, p. 4)
- A6: the simpler agent learns faster than the target and its policy can be expressed in the target's action space (reader's inference, Sec. 4.1, p. 5)
- A7: the action space is represented as a product of independent factors: six for the 756 actions,
  and the same factorised form for the 540 actions of the core experiments (Sec. 4.1, p. 5, Sec. 4.2, p. 6)
- A8: infinitely many trajectories from a fixed mixture with alpha strictly between 0 and 1, a large enough softmax network and a globally convergent optimiser (Sec. 3.2, p. 3, App. F, p. 10)
- A9: multitask training covers three DMLab levels, one navigation and two laser tag (Sec. 4.3, pp. 7-8)

## Claims

- C1: With a fixed mixture and the stated conditions, minimising the KL loss makes pi_2 converge to
  pi_1 (Remark 1 and Proposition 1) [A8] (Sec. 3.2, p. 3, App. F, p. 10)
- C2: The small (9-action) space learns faster but ends worse than the big (756-action) space [A1, A2, A3, A7] (Sec. 4.1, p. 5, Fig. 3, Fig. 4, p. 6)
- C3: M&M over action spaces learns fast and ends above the big action space on the 4-level DMLab
  average; per the Fig. 3 caption all M&M variants beat both baselines in data efficiency and
  performance (curves: mean of 3 populations of 10, up to 2000-2500M frames)
  [A1, A2, A3, A4, A5, A6, A7] (Sec. 4.1, p. 5, Fig. 3, Fig. 4, p. 6)
- C4: Sharing the head weights for common actions, or masking the KL to the teacher's actions,
  does about the same as or worse than the plain KL on the tested levels
  [A1, A2, A3, A4, A5, A6, A7] (Sec. 4.1, p. 5, Fig. 3, p. 6)
- C5: In the action-space runs (one example run shown) the agent switches fully to the big space
  early, and the spread of actions it takes grows during training
  [A1, A2, A3, A4, A5, A6, A7] (Sec. 4.1, p. 6, Fig. 5, p. 6)
- C6: M&M from a feed-forward to an LSTM core raises final human-normalised score (the text says
  a 20% increase over the four tasks) but is no longer as fast as the feed-forward agent early on
  [A1, A2, A3, A4, A5, A7] (Sec. 4.2, p. 6, Fig. 7, p. 7)
- C7: An FF+LSTM skip-connection agent (a significantly bigger model) improves on the LSTM-only
  model, usually learns even slower, and has dynamics very similar to M&M's, which the authors
  take to explain M&M's lack of early speed-up [A1, A2, A3, A7] (Sec. 4.2, pp. 6-7, Fig. 6, p. 7)
- C8: M&M with two LSTM agents significantly underperforms the other baselines in speed and
  performance, so the authors argue the KL cost alone does not explain the gain
  [A1, A2, A3, A4, A5, A7] (Sec. 4.2, p. 7, Fig. 6, p. 7)
- C9: PBT finds curricula of different length per level: quick switches on the navigation levels,
  a much slower one on laser tag, and on Nav Maze Static 01 a switch to the LSTM, a return to a
  roughly 0.5 mixture and a final switch back (single example runs)
  [A1, A2, A3, A4, A5, A7] (Sec. 4.2, p. 7, Fig. 8, p. 7)
- C10: A plain shared multitask agent concentrates on the high-reward navigation level and does
  comparatively poorly on the two laser tag levels [A1, A2, A3, A9] (Sec. 4.3, p. 8, Fig. 9, p. 8)
- C11: The M&M central agent is much more even across the three tasks: it plays both laser tag
  levels well while "slightly" sacrificing the navigation level, giving a much higher minimum
  score [A1, A2, A3, A4, A5, A9] (Sec. 4.3, p. 8, Fig. 9, p. 8)
- C12: The authors attribute part of the multitask gain to transfer in policy space being
  invariant to reward scale [A4, A9] (Sec. 4.3, p. 8)
- C13: The 1 - alpha scaled KL(pi_1, pi_2) is an upper bound on KL(pi_mm, pi_2) with stronger
  regularisation (derived), and in preliminary experiments the two behaved similarly [A5] (App. G, p. 11)

## Implementation notes

- Network: conv 16 8x8 stride 4, conv 32 4x4 stride 2, linear 256, concatenate one-hot last action
  and last reward, LSTM 256, linear policy and value heads (source: App. A, p. 9)
- lambda = 1.0 for action spaces, 100.0 for core and multitask (source: App. C, p. 9)
- PBT: population 10; ready every 300 episodes; copy a random agent if significantly better (t-test,
  p < 5%, last 30 episode returns); lr and entropy cost multiplied by 1.2 or 0.8; alpha +-0.05;
  explore with probability 25% (source: App. B, p. 9)
- Initial distributions: lr loguniform(1e-5, 1e-3), entropy loguniform(1e-4, 1e-2), alpha
  loguniform(1e-3, 1e-2) (source: App. B, p. 9)
- Eval: single task uses pi_mm returns; multitask uses pi_mt returns from a separate evaluation
  worker per learner (source: App. B.1, App. B.2, p. 9)
- Compute per agent: 100 CPU actors and one K80 GPU learner; unroll 100; RMSProp decay 0.99,
  epsilon 0.1; discount 0.99; baseline cost 0.5; rewards clipped at 1; action repeat 4
  (source: App. D, p. 10)
- The 756 actions are all combinations with rotation about z limited to 5 values and about x to 3
  (source: Sec. 4.1, p. 5)
- A curve's frame count is read as per population member, so a population of 10 costs about 10x
  as many environment frames (source: assumption)
- How multitask eval combines the three tasks' returns into one PBT fitness is not stated; a
  per-task normalised mean or minimum would be a choice (source: assumption)

## Limitations / open questions

- Only K = 2 is run, although the effective curriculum passes through all mixtures (Sec. 4, p. 4).
- No inner-activation matching or Jacobian (Sobolev) matching; policy matching sufficed here, and
  bigger models may need them (App. H, p. 11).
- Using the central policy's performance for PBT costs extra evaluations (Sec. 3.4, p. 4).
- Fig. 9 read by eye (approximate), at 4000M frames summed over tasks: navigation about 66 for the
  plain multitask agent, 64 for the mixture, 53 for the central agent; LT Chasm about 34, 45, 43;
  LT Horseshoe Color about 48, 61, 57. The navigation loss of the central agent is about a fifth,
  which the text calls slight (Fig. 9, p. 8).
- Internal inconsistency: the text's 20% gain is hard to match to Fig. 7, where M&M ends near 1.17
  and the LSTM near 1.04 (feed-forward near 0.90), read by eye (Sec. 4.2, p. 6, Fig. 7, p. 7).
- Internal inconsistency: the two-LSTM control is said to underperform all other baselines, but in
  Fig. 6 it ends above the feed-forward agent on some levels (Sec. 4.2, p. 7, Fig. 6, p. 7).
- Open question: Fig. 6 seems to show FF+LSTM learning quickly on several levels, against the
  text's "usually learns even slower"; check before relying on C7.
- The Fig. 8 legend names a "Rat Exploration" level where Fig. 6 and the text have Explore Object
  Location Small; the paper does not say they are the same (Fig. 6, Fig. 8, p. 7).
- Open question: no run isolates PBT's contribution to M&M against a hand schedule for alpha.
- Open question: whether this helps a small target agent (the paper's targets are the more complex
  ones), a pretrained teacher, or Atari; none is tested. Per-task single-agent baselines are not
  reported for the multitask experiment.

## Related

- uses [[espeholt2018impala]]: the learner and V-trace correction.
- related [[rusu2016policy]]: the KL loss resembles policy distillation, but the control policy
  mixes student and teacher (Sec. 3.2, p. 3).
- related [[parisotto2016actor]]: cited for distilling several policies into one and for activation
  matching (Sec. 2, p. 2, App. H, p. 11).
- related [[teh2017distral]]: cited for co-distillation and a teacher regularised towards the
  student (Sec. 2, p. 2, App. C, p. 10).
- related [[hinton2014distilling]]: cited for distillation (Sec. 2, p. 2).
- uses [[jaderberg2017population]]: PBT adapts the mixing weight, learning rate and entropy cost
  (Sec. 3.4, p. 4, App. B, p. 9).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
