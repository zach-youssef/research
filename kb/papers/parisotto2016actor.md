---
id: parisotto2016actor
title: "Actor-Mimic: Deep Multitask and Transfer Reinforcement Learning"
authors: [Emilio Parisotto, Jimmy Lei Ba, Ruslan Salakhutdinov]
year: 2016
venue: ICLR 2016
url: https://arxiv.org/abs/1511.06342
arxiv: 1511.06342
doi:
pdf_sha256: c87a7e403eae6d35e4283bf0f8f41bda229baaf6fa62d98c96c7ab46befcdb7d
tags: [distillation, actor-mimic, atari, multi-task, transfer, imitation-learning, dqn]
area: game-agents
area2: cross-domain-transfer
status: read
read: 2026-12-05
---

# Actor-Mimic: Deep Multitask and Transfer Reinforcement Learning

<!-- Read: arXiv v4 (22 Feb 2016), all 16 pages with appendices A-F. arXiv licence:
nonexclusive-distrib 1.0; this note paraphrases. -->

## TL;DR

One network mimics several single-game DQN experts' softmax policies (optionally also their
features), then initialises DQNs on new games. Near expert on 7 of 8 games by the authors' reading;
pretraining speeds some new games, does little or hurts on others.

## Problem

DQN learns one game per network, so it can't share structure between games or reuse it on new ones
(Sec. 1, p. 1). Regressing Q-values from experts was hard because their ranges differ widely across
games (Sec. 3.1, p. 2).

## Method

- Expert policy: Boltzmann `π_E(a|s) ∝ exp(Q_E(s,a)/τ)` over the game's actions (Eq. 3, p. 3).
- Policy regression: cross-entropy between expert and Actor-Mimic Network (AMN) policies
  (Eq. 4, p. 3); τ = 1 in all cases (App. B, p. 11).
- Feature regression: `||f_i(h_AMN(s)) - h_Ei(s)||²` from the pre-output layer, with a per-game
  regressor f_i; total loss policy + β × feature (Eq. 5-6, p. 3). f_i linear, β = 0.01, used for
  the transfer experiments only (Sec. 5.1, p. 6, App. B, p. 11).
- Data: trajectories sampled from the AMN (not the expert) while it learns, ε-greedy with ε = 0.1;
  the expert labels those states (Sec. 3.1, p. 3, App. B, p. 11).
- Output: one 18-unit layer with invalid actions masked per game; Adam; a 100,000-frame replay per
  game, a tenth of DQN's; no weight decay (App. B, p. 11).
- Transfer: drop the final softmax, use the AMN weights to initialise a DQN on a new game, and train
  it with ordinary Q-learning. No expert on the new game (Sec. 3.4, p. 4).
- Analysis: L2-regularised policy regression with a linear approximator (Sec. 4, pp. 4-5, App. A,
  pp. 10-11).

## Assumptions

- A1: A trained DQN expert exists for every source game and can be queried on any state the AMN
  visits (Sec. 3.1, pp. 2-3)
- A2: Games share one input format (pixels of equal dimensions) and a common discrete action set of
  18 (Sec. 6, p. 8, App. B, p. 11)
- A3: Atari 2600 games, test epochs of 125,000 frames with ε = 0.05 (Fig. 1, p. 5)
- A4: Target games share enough with the source games for the features to help (Sec. 7, p. 8)
- A5: The approximator is linear in a compact K-dimensional state feature, with weight decay
  (Sec. 4, p. 4)
- A6: The MDP is irreducible and aperiodic under every policy the operator Γ induces, and Γ (Q to
  ε-greedy policy) is Lipschitz continuous (Thm. 1, p. 5)
- A7: The learning rates satisfy sum α_t = ∞ and sum α_t² < ∞, with a fixed sampling policy
  (Lemma 1, p. 4)
- A8: Deviating for one action changes the reward-to-go by an amount bounded by u, and the loss
  converges to ε (Prop. 1, p. 5)

## Claims

- C1: An AMN with the architecture of one expert DQN, trained on 8 games by policy regression, comes
  close to expert level on 7 of the 8 (the paper's reading; see C2 for the numbers) [A1, A2, A3]
  (Sec. 5.1, p. 6)
- C2: AMN as percent of expert, mean reward / max reward (AMN averaged over 2 networks): Atlantis
  288.2/108.0, Boxing 93.61/93.00, Breakout 127.0/97.98, Crazy Climber 59.33/63.22, Enduro
  109.1/85.00, Pong 78.01/93.25, Seaquest 27.51/23.64, Space Invaders 68.44/63.94 [A1, A2, A3]
  (Table 1, p. 6)
- C3: The AMN took about 20 epochs (5M frames per game) to settle to stable behaviour, against up to
  50M frames for the experts; Table 1 uses 100 epochs (25M frames per game) [A1, A3]
  (Sec. 5.1, Table 1, p. 6)
- C4: The AMN's reward varies noticeably less than the expert DQN's in every game except Atlantis
  and Pong [A1, A3] (Sec. 5.1, p. 6)
- C5: Sampling trajectories from the AMN while it learns gave better results than sampling from the
  expert (stated without numbers) [A1, A3] (Sec. 3.1, p. 3)
- C6: Two jointly trained 8-game DQN baselines (shared trunk, or shared convolutions with per-game
  heads) were less stable and consistently below the AMN over 40 epochs, progressing on a few games
  and hardly at all on others such as Breakout or Pong [A2, A3] (App. C, Fig. 2-3, pp. 11-12)
- C7: Pretraining on 13 source games (large AMN, 4M frames per game) clearly speeds DQN learning on
  Breakout, Star Gunner and Video Pinball, saving at least up to 5M frames each (about 4 GTX Titan
  days with the large network) [A1, A2, A3, A4] (Sec. 5.2, Table 2, pp. 6-7)
- C8: Average test reward at 10M frames, random / AMN-policy / AMN-feature initialisation:
  Breakout 258.7/311.3/225.5, Gopher 1539/1142/982.4, Krull 6005/7835/6923, Road Runner
  31647/31416/23342, Robotank 34.04/23.02/23.29, Star Gunner 45322/53642/56839, Video Pinball
  11893/123337/26379 [A1, A2, A3, A4] (Table 2, p. 7)
- C9: Krull and Road Runner gain early but not much overall; Gopher and Robotank get no significant
  benefit, and Robotank shows negative transfer [A1, A2, A3] (Sec. 5.2, p. 7)
- C10: Feature regression speeds up Star Gunner much more than policy regression alone, but can hurt
  elsewhere [A1, A2, A3, A4] (Sec. 3.2, Sec. 5.2, p. 3, pp. 6-7)
- C11: A larger AMN transfers more easily than a small one, and training it too long on the source
  games hurts transfer, likely by overfitting (no numbers) [A1, A2, A3] (Sec. 5.2, p. 6)
- C12: With a fixed sampling policy, SGD on the regularised policy regression converges almost
  surely to a unique solution [A5, A7] (Lemma 1, Sec. 4.1, p. 4)
- C13: Iterating "fit, then act ε-greedily on the fitted Q" converges almost surely to a unique
  policy and parameters [A5, A6, A7] (Thm. 1, p. 5)
- C14: If the iterative algorithm's loss converges to ε, then J_T(π_AMN) ≤ J_T(π_E) + uTε / log 2:
  linear in T when sampling from the AMN, quadratic if only from the expert [A1, A5, A6, A8]
  (Prop. 1, Sec. 4.3, p. 5)

## Implementation notes

- Small AMN (8 games): conv 8×8×32 stride 4, 4×4×64 stride 2, 3×3×64 stride 1, 512 FC, 18 outputs
  (source: App. C, p. 12).
- Transfer AMN: conv 8×8×256 /4, 4×4×512 /2, 3×3×512 /1, 3×3×512 /1, FC 2048, FC 1024, 18
  (source: App. D, p. 13).
- Experts and all DQNs follow [[mnih2015human]], with a 1M-frame replay (source: App. B, p. 11).
- Transfer sources: Assault, Atlantis, Beam Rider, Boxing, Crazy Climber, Demon Attack, Enduro,
  Fishing Derby, Kangaroo, Name This Game, Pong, Seaquest, Space Invaders (source: Fig. 4, p. 14).
- How training alternates between games, the learning rate and the batch size are not given
  (source: App. B, p. 11).
- Geometric means of C2's ratios, computed for this note: 86.9% (mean reward), 72.3% (max)
  (source: Table 1, p. 6).

## Limitations / open questions

- The goal is shared supervision, not cheaper test-time inference (Sec. 6, p. 8). No per-game
  student is distilled from the multi-game network: transfer is weight initialisation for further RL
  (Sec. 3.4, p. 4).
- "7 of 8 close to expert" includes mean ratios of 59.33% (Crazy Climber) and 68.44% (Space
  Invaders) (Sec. 5.1, Table 1, p. 6).
- C5 and the "empirical observations confirm" remark for C14 show no on-policy versus expert-sampled
  comparison (Sec. 3.1, p. 3, Sec. 4.3, p. 5).
- The theory (C12-C14) covers a linear approximator with weight decay λ > 0, and its proof divides
  by λ (Sec. 4, p. 4, App. A, p. 11); the experiments train a deep convolutional network with no
  weight decay (App. B, p. 11), so it gives no guarantee for the trained network.
- Targeted choice of source tasks is left to future work (Sec. 7, p. 8).
- Table 2 labels two Gopher columns "8 mil" (p. 7).
- Prop. 1 prints the cost-to-go condition as "≥ u"; the DAgger theorem it follows needs an upper
  bound ([[ross2011reduction]]), which A8 assumes (reader's remark, Prop. 1, p. 5).
- Open question: ε-greedy is discontinuous in Q, so can the Lipschitz condition A6 hold? The proof
  also takes the Lipschitz constant "≥ c" to get a contraction (App. A, p. 11).

## Related

- uses [[hinton2014distilling]]: matching a teacher's softmax outputs (Sec. 6, pp. 7-8).
- extends [[ross2011reduction]]: DAgger-style sampling from the learner, for several tasks
  (Sec. 4.3, Sec. 6, p. 5, p. 8).
- uses [[mnih2015human]]: the expert DQNs and the transfer learner.
- related [[rusu2016policy]]: distills DQN teachers on teacher-generated data instead.
- related [[romero2015fitnets]]: cited as a similar use of a teacher's intermediate features, there as
  hints for a thinner, deeper student (Sec. 6, p. 8).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
