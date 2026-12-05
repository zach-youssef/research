---
id: rusu2016policy
title: Policy Distillation
authors: [Andrei A. Rusu, Sergio Gómez Colmenarejo, Çağlar Gülçehre, Guillaume Desjardins, James Kirkpatrick, Razvan Pascanu, Volodymyr Mnih, Koray Kavukcuoglu, Raia Hadsell]
year: 2016
venue: ICLR 2016
url: https://arxiv.org/abs/1511.06295
arxiv: 1511.06295
doi:
pdf_sha256: 662b57dcdfde39272f3758d2d7e8e0bc4d98a007dbab530abb15df9e803534db
tags: [distillation, policy-distillation, atari, model-compression, multi-task, dqn]
area: game-agents
area2: rl-algorithms
status: read
read: 2026-12-05
---

# Policy Distillation

<!-- Read: arXiv v2 (7 Jan 2016; its header still says "Under review"), all 13 pages with appendices
A-D. Venue: the p. 1 header and arXiv's comment only say submitted; acceptance is from the ICLR 2016
accepted-papers list (https://iclr.cc/archive/www/doku.php%3Fid=iclr2016:accepted-main.html, read
2026-12-05). arXiv licence: nonexclusive-distrib 1.0; this note paraphrases. -->

## TL;DR

Trains student networks on a DQN teacher's gameplay by KL to its sharpened Q-value softmax
(τ = 0.01). On Atari, students 4× and 15× smaller match or beat teachers (geometric mean), and one
network distilled from 10 teachers reaches 89.3% of them.

## Problem

DQN needs large per-game networks and long training; multi-game DQN fails to reach single-game
performance (Sec. 1, p. 1, Sec. 3.3, p. 4). Unlike class probabilities, Q-values are unbounded,
scale-dependent and nearly equal across actions in many states (Sec. 1, pp. 1-2).

## Method

- What is distilled: the teacher's Q-value vector on each stored observation; no features. Three
  losses (Sec. 3.2, pp. 3-4):
  - NLL of the teacher's argmax action;
  - MSE between teacher and student Q-values, `||q^T - q^S||²`;
  - KL from `softmax(q^T / τ)` to `softmax(q^S)`; τ is applied to the teacher only, τ < 1 sharpens.
- Data: the trained, frozen teacher plays; inputs and its Q-values go into a replay memory; the
  student is trained by supervised learning (Fig. 2a, Sec. 4.1, pp. 4-5). Trajectories are entirely
  the teacher's, unlike DAgger (Sec. 2, p. 2).
- Teacher play: up to 30 null-ops, greedy with 5% random actions, episodes up to 30 min (108,000
  frames). Replay holds 10 hours (540,000 steps at 15 Hz); 10,000 minibatch updates (RMSProp) after
  each new hour (App. A, p. 10).
- Multi-task: n single-game DQN teachers, one replay memory each, student switches game every
  episode; shared trunk with a separate MLP output "controller" per game, selected by the game id
  (Fig. 2b, Sec. 3.3, p. 4).
- Online distillation: during DQN training, the network is saved at each new high score and the
  student is distilled from that best-so-far policy (Sec. 4.5, pp. 7-8).
- Evaluation: 100 starts sampled from human expert play, 5% ε, up to 30 min; human points before the
  start are discarded. Not comparable to null-op scores. Multi-game summaries are geometric means of
  student/teacher score ratios (Sec. 4.1, p. 5, App. A, pp. 10-11).

## Assumptions

- A1: Discrete actions, with a teacher that outputs a value for every valid action (Sec. 3.1-3.2,
  pp. 2-3)
- A2: A trained teacher exists for each game and can be run in the emulator to generate hundreds of
  hours of gameplay (Sec. 4.1, p. 5, App. A, p. 10)
- A3: The student sees the same observations as the teacher (4-frame input) and learns from
  teacher-generated trajectories only (Table A1, p. 10, Sec. 2, p. 2)
- A4: Atari 2600 games, scored from human-start positions with ε = 5% (Sec. 4.1, p. 5, App. A, p. 10)
- A5: The 5% random teacher actions give enough state coverage for the student (App. A, p. 10)
- A6: In multi-task use the game identity is given at training and test time (Sec. 3.3, p. 4)

## Claims

- C1: With the teacher's architecture, on 4 games, KL (τ = 0.01) scored highest: percent of DQN for
  MSE / NLL / KL was Breakout 33.9 / 77.6 / 94.7, Freeway 99.4 / 101.4 / 103.5, Pong
  94.4 / 94.9 / 100.9, Q*bert 122.2 / 147.6 / 155.0 [A1, A2, A3, A4, A5] (Table 1, p. 5)
- C2: τ = 0.01 was the best of 1.0, 0.1, 0.01 and 0.001 in preliminary runs on 4 of the 10 games;
  sharpening, not softening, the teacher's Q-values suits this domain [A1, A4]
  (Sec. 4.2, p. 6, App. A, p. 10)
- C3: A student with 427,874 parameters (25% of DQN's 1,693,362; about 4×) reaches 108.3% geometric
  mean over 10 games; per game 78.6% (Space Invaders) to 142.7% (Seaquest), 8 of 10 at or above the
  teacher [A1, A2, A3, A4, A5] (Table A1, Table B1, pp. 10-11)
- C4: A student with 113,346 parameters (7%; about 15×) reaches 101.7% geometric mean; per game
  49.4% (Space Invaders) to 163.5% (Seaquest), 6 of 10 at or above the teacher
  [A1, A2, A3, A4, A5] (Table A1, Table B1, pp. 10-11)
- C5: A student with 61,954 parameters (4%; about 27×) reaches 83.9% geometric mean; per game 20.9%
  (Space Invaders) to 137.4% (Seaquest), 4 of 10 at or above the teacher [A1, A2, A3, A4, A5]
  (Table A1, Table B1, pp. 10-11)
- C6: On 3 games (Freeway, Pong, Q*bert), with one multi-controller network of about teacher size
  (1,882,668 parameters, about 90% shared): jointly trained Multi-DQN reaches 83.5% of single-task
  DQN, Multi-Dist-NLL 105.1% and Multi-Dist-KL 116.9% [A1, A2, A3, A4, A5, A6]
  (Sec. 4.4, Table A2, Table B2, p. 7, p. 11)
- C7: One network distilled (KL) from 10 teachers, 4× a DQN (6,756,721 parameters), reaches 89.3%
  geometric mean; per game Beamrider 55.2, Breakout 71.1, Enduro 128.9, Freeway 102.9, Ms.Pacman
  89.3, Pong 99.6, Q*bert 132.9, Seaquest 154.7, Space Invaders 31.8, Riverraid 106.4%
  [A1, A2, A3, A4, A5, A6] (Table 2, Table A2, p. 7, p. 11)
- C8: In preliminary experiments a jointly trained 10-game DQN failed to reach higher than chance on
  most of the games (no numbers given) [A4, A6] (Sec. 4.4, p. 7)
- C9: Online distillation from the best-so-far DQN gives a much more stable policy than the DQN being
  trained, with similar or equal performance; shown for Q*bert, Pong and Breakout, 2 seeds each
  [A1, A2, A4] (Sec. 4.5, Fig. 5, Fig. C1, pp. 7-8, p. 12)
- C10: Distillation works for these RL policies without an iterative scheme and without the student
  controlling the distribution of its training data [A1, A2, A3, A4, A5] (Sec. 5, p. 8)
- C11: Each single-game student used 500 hours of teacher gameplay, under 50% of what trained each
  teacher, and can train much faster than real time, typically converging in a few days
  [A2] (App. A, p. 10)

## Implementation notes

- Conv filters / FC units: teacher 32-64-64 / 512; net1 16-32-32 / 256; net2 16-16-16 / 128; net3
  16-16-16 / 64; output up to 18 actions; most saved parameters are in the first FC layer
  (source: Table A1, p. 10).
- 10-game net: conv 64-64-64, FC 1500, then a 128-unit controller per game (source: Table A2, p. 11).
- Primary learning rates 1e-4 to 1e-3 gave robust results, with maximum rates 1e-3 to 1e-1; the exact
  value used is not given (source: App. A, p. 10).
- Data budget: 500 hours for all but the largest network, which used 34,000 hours over 10 games
  (source: App. A, p. 10).
- The KL formula has no T² factor, unlike [[hinton2014distilling]]; with τ applied to the teacher only
  the student's Q-head learns logits at the sharpened scale, not Q-values (source: assumption).
- Minibatch size and filter strides are not restated; take DQN's (source: [[mnih2015human]]).

## Limitations / open questions

- No latency or throughput is measured: "more efficient" rests on parameter counts (Abstract, p. 1).
- No experiment compares teacher-generated with student-generated training data (Sec. 2, p. 2).
- The abstract's "outperforms the teachers" for the multi-task agent matches the 3-game result
  (116.9%), not the 10-game one (89.3%) (Abstract, p. 1, Table 2, p. 7).
- Table 2 prints Freeway as 102.9%, while its rounded scores give 103.1% (p. 7).
- τ was chosen using scores on 4 of the evaluation games (App. A, p. 10).
- The authors speculate that DQN needs the larger network during Q-learning, so a small DQN trained
  directly does worse (Sec. 4.3, p. 6).
- Open question: with a teacher that outputs an action distribution (not Q-values), is any sharpening
  still wanted?
- Open question: would on-policy (DAgger-style) data recover the large per-game losses of the smallest
  students, such as Space Invaders?

## Related

- uses [[hinton2014distilling]]: the temperature-softmax KL loss, adapted to sharpen Q-values.
- uses [[mnih2015human]]: DQN supplies the teachers, the architecture and the data conditions.
- related [[ross2011reduction]]: contrasted with DAgger; here only the teacher generates trajectories.
- related [[romero2015fitnets]]: cited only among later applications of distillation (Sec. 2, p. 2).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
