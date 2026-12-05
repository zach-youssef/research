---
id: wang2016dueling
title: Dueling Network Architectures for Deep Reinforcement Learning
authors: [Ziyu Wang, Tom Schaul, Matteo Hessel, Hado van Hasselt, Marc Lanctot, Nando de Freitas]
year: 2016
venue: ICML 2016 (read as arXiv v3)
url: https://arxiv.org/abs/1511.06581
arxiv: 1511.06581
doi:
pdf_sha256: 11239e342d42a03836fc9772b1a408bd8c2d483a86b5a18202dd1ef4d1f86a47
tags: [dueling-network, advantage, double-dqn, prioritized-replay, atari, evaluation-protocol]
area: rl-algorithms
area2:
status: read
read: 2026-12-05
---

# Dueling Network Architectures for Deep Reinforcement Learning

## TL;DR

A Q-network with separate state-value and action-advantage streams, merged by subtracting the mean
advantage, trained with Double DQN. It beats single-stream baselines on most of 57 Atari games; with
prioritized replay it reaches 591.9% mean / 172.1% median human-normalised score (no-op starts).

## Problem

Deep RL reused standard networks. In many states the action hardly matters, yet a single-stream
Q-network only updates the chosen action's value (Sec. 3, p. 4; Sec. 5, p. 8).

## Method

- Shared convolutions, then two fully connected streams: scalar V(s) and an advantage per action
  A(s,a) (Sec. 3, p. 4).
- Q = V + A is unidentifiable (Eq. 7). Alternatives subtract max_a' A (Eq. 8) or the mean over
  actions (Eq. 9); all experiments use the mean (pp. 4-5).
- Learner: Double DQN with uniform replay, or rank-based prioritized replay (Sec. 2.2-2.3, p. 4,
  Alg. 1, p. 11).
- Atari network: 32 8x8/4, 64 4x4/2, 64 3x3/1 convolutions; each stream a 512-unit layer; ReLUs
  (Sec. 4.2, p. 6).
- Optimiser and hyperparameters of van Hasselt et al. (Double DQN) except a "slightly lower" learning
  rate; the gradient entering the last convolution is scaled by 1/sqrt(2); gradient norm clipped at
  10 (Sec. 4.2, p. 6).
- Prioritized variants: exponents as in Schaul et al. (priority 0.7, importance annealed 0.5 to 1);
  learning rate 6.25e-5 and clip norm 10, roughly re-tuned on 9 games (p. 8).

**Names.** "Single" = the original Double DQN of van Hasselt et al.; "Single Clip" = Double DQN
retrained with gradient-norm clipping and a 1024-unit hidden layer; "Duel Clip" = dueling; "Nature
DQN" = Mnih et al. 2015. "Clip" is gradient clipping, **not** reward clipping (p. 6). The appendix
columns are DQN, DDQN, Duel, Prior., Prior. Duel.; Single Clip has no per-game column
(Table 2-5, pp. 12-15).

**Evaluation.** Up to 30 no-op starts; or human starts: 100 points from expert play, up to 108,000
frames, rewards after the start only (pp. 6-7). Improvement over a baseline is
(agent - baseline) / (max(human, baseline) - random) (Eq. 10, p. 6).

**Which DDQN is tabled** (reader's check): the DDQN column's means and medians equal "Single" in
Table 1 under both conditions, and its human-start random, human and DDQN values equal the **tuned**
Double DQN, random and human of [[vanhasselt2016double]] (its Table 5) on all 57 games.

**Table 1 summary** (mean / median, 57 games, % of human) (Table 1, p. 7):

| Agent | 30 no-ops | Human starts |
|---|---|---|
| Prior. Duel Clip | 591.9 / 172.1 | 567.0 / 115.3 |
| Prior. Single | 434.6 / 123.7 | 386.7 / 112.9 |
| Duel Clip | 373.1 / 151.5 | 343.8 / 117.1 |
| Single Clip | 341.2 / 132.6 | 302.8 / 114.1 |
| Single | 307.3 / 117.8 | 332.9 / 110.9 |
| Nature DQN | 227.9 / 79.1 | 219.6 / 68.5 |

**Video Pinball** (reader's transcription; Table 2, p. 12; Table 3, p. 13; Table 4, p. 14; Table 5, p. 15):

| Row | Random | Human | DQN | DDQN | Duel | Prior. | Prior. Duel |
|---|---|---|---|---|---|---|---|
| no-op raw | 16256.9 | 17667.9 | 196760.4 | 309941.9 | 98209.5 | 282007.3 | 479197.0 |
| no-op % | | | 1113.7 | 1754.3 | 555.9 | 1596.2 | 2712.2 |
| human raw | 20452.0 | 15641.1 | 154414.1 | 367823.7 | 110976.2 | 295972.8 | 447408.6 |
| human % | | | 987.2 | 2351.6 | 709.5 | 1892.3 | 2860.5 |

## Assumptions

- A1: actions are discrete (p. 3)
- A2: policy-evaluation test: a small corridor MDP with exact Q^pi, expected-SARSA targets, a fixed
  epsilon-greedy behaviour policy over Q* (epsilon 0.001), extra actions being added no-ops (p. 5)
- A3: Atari 2600 through ALE, 57 games, one agent per game from pixels with shared hyperparameters,
  following the Double DQN setup (p. 6)
- A4: evaluation with up to 30 no-op starts (p. 6)
- A5: evaluation from 100 human-expert starts, up to 108,000 frames (p. 7)
- A6: dueling uses mean subtraction, gradient rescaling by 1/sqrt(2), clip norm 10 and a lowered
  learning rate (p. 5, p. 6)
- A7: prioritized agents use rank-based replay with Schaul et al.'s exponents, and a learning rate and
  clip norm roughly re-tuned on 9 games (p. 8)

## Claims

- C1: Subtracting the mean advantage loses the exact V/A meaning but is more stable to optimise than
  subtracting the max, and keeps the action ranking of Q = V + A; a softmax version gave similar
  results (no numbers) [A1] (Eq. 9, p. 5)
- C2: Using Q = V + A directly performs poorly because V and A are unidentifiable (no numbers) [A1]
  (Eq. 7, p. 4)
- C3: In corridor policy evaluation, dueling and single-stream networks converge about equally fast
  with 5 actions; dueling is better with 10 and 20, the gap growing with the action count [A1, A2]
  (Fig. 3, p. 6, p. 5)
- C4: No-op starts: Duel Clip reaches mean 373.1% and median 151.5%, against Single Clip 341.2% /
  132.6%, Single 307.3% / 117.8% and Nature DQN 227.9% / 79.1% [A3, A4, A6] (Table 1, p. 7)
- C5: No-op starts: Duel Clip beats Single Clip on 43 of 57 games and Single on 46 of 57; on the 30
  games with 18 actions it is better on 26 [A3, A4, A6] (p. 7)
- C6: Duel Clip reaches human-level performance on 42 of 57 games [A3, A4, A6] (p. 7)
- C7: Human starts: Duel Clip reaches 343.8% / 117.1% against Single Clip 302.8% / 114.1% and Single
  332.9% / 110.9%; it beats Single on 40 of 57 games and on 25 of 30 with 18 actions [A3, A5, A6]
  (Table 1, p. 7)
- C8: Single Clip performs better than Single, a gain the authors verified is mostly due to gradient
  clipping [A3, A4] (p. 7, Table 1, p. 7)
- C9: Prioritized dueling reaches 591.9% / 172.1% (no-ops) and 567.0% / 115.3% (human starts),
  against prioritized single-stream 434.6% / 123.7% and 386.7% / 112.9%, called the new state of the
  art [A3, A4, A5, A6, A7] (Table 1, p. 7, p. 8)
- C10: In Seaquest after DDQN training the average action gap is about 0.04 while the average state
  value is about 15, so small noise can reorder actions; dueling is robust to this [A1, A3] (Sec. 5,
  pp. 8-9)
- C11: Saliency maps in Enduro show the value stream attending to the horizon and score, and the
  advantage stream mainly to cars about to collide (qualitative) [A3] (Fig. 2, p. 2, p. 8)
- C12: Scaling the gradient entering the last convolution by 1/sqrt(2) mildly increases stability
  (no numbers) [A3, A6] (p. 6)
- C13: The prioritized dueling agent performs significantly better than both the prioritized
  baseline and the dueling agent alone [A3, A4, A5, A6, A7] (p. 8, Fig. 5, p. 8)

## Implementation notes

- DDQN target with the reward alone on terminal transitions (source: Alg. 1, p. 11)
- The learning rate is "slightly lower" than van Hasselt et al.'s, with no value given: "we do not do
  this for double DQN as it can deteriorate its performance" (source: Sec. 4.2, p. 6)
- Whether Single Clip, a retrained single-stream Double DQN run with "exactly the same procedure",
  used the lowered rate is ambiguous; the parenthetical suggests it kept the original one
  (source: assumption)
- Training length, replay size, exploration and evaluation epsilon, episode count and the no-op time
  limit are not restated; they are said to follow van Hasselt et al.
  (source: [[vanhasselt2016double]], Sec. 4.2, p. 6)
- Which of that paper's settings the no-op DDQN column used (tuned, and 5 or 30 minutes) is not
  stated. Its no-op scores differ from that paper's untuned 5-minute ones; tuned is likely, as for
  human starts; [[vanhasselt2016magnitude]] labels them 30 minutes (source: assumption)
- Licence: arXiv non-exclusive distribution licence 1.0; this note paraphrases and quotes numbers
  only (source: https://arxiv.org/abs/1511.06581)

## Limitations / open questions

- No seeds or variance are reported for Atari (reader's observation).
- C8 against Table 1: it holds on no-ops and on the human-start median, not on the human-start mean
  (Single Clip 302.8%, Single 332.9%) (reader's comparison, Table 1, p. 7).
- Internal inconsistency: C13 against Table 1: on human starts the prioritized dueling median
  (115.3%) is below Duel Clip's (117.1%). Reader's count from Table 2 (no-ops): Prior. Duel beats
  Prior. on 36 games, ties 2, loses 19 (p. 7, p. 12).
- Duel Clip changes several things against Single; Single Clip is the matched control, but its
  per-game scores aren't given (p. 6, pp. 12-15).
- Internal inconsistency: Video Pinball's percentages in Tables 4 and 5 equal 100 * score / human,
  with no random score subtracted, in all five columns (reader's computation). With
  (score - random) / |human - random|, no-op DDQN would be about 20814%, not 1754.3%. Table 1's means
  include the printed values: recomputed with the standard formula, the no-op means would be DQN
  432.6, Single 641.5, Duel 465.1, Prior. 736.5, Prior. Duel 1119.9, which changes the order of
  Single and Duel. Medians are unaffected on no-ops.
- Human starts, same row: Video Pinball's human score is below random. Reader's recomputation of the
  means with |human - random|: DQN 251.2, Single 418.3, Duel 364.4, Prior. 454.1, Prior. Duel 672.5
  (Single again above Duel) (Table 3, p. 13, Table 5, p. 15).
- Fig. 4 and Fig. 5 likewise match Eq. 10 for Video Pinball only with random = 0 (-68.31% and
  69.92%) (reader's computation, p. 7, p. 8).
- Other normalised cells differ from the formula applied to the printed raw scores by at most about
  37 points (Double Dunk Prior. no-op, 1723.3 vs 1686.4, about 2%; also Boxing, Robotank), consistent with rounded human or random values
  (reader's inference).
- Internal inconsistency: the Duel column of Table 4 has median 151.4, while Table 1 says
  151.5 (p. 7, p. 14).
- "Human level on 42 of 57" matches a 75%-of-human threshold on Table 4 (42 games); at 100% it is 37
  (reader's count, p. 7, p. 14).
- Recounts from Table 2 and Table 3 agree with C5 and C7 for Single (46 wins, 1 tie, 10 losses;
  18 actions 26, 1, 3; human starts 40 and 25 wins). The 26-of-30 sentence doesn't name its baseline
  clearly; it matches Single (reader's check, p. 7).

## Related

- uses [[vanhasselt2016double]]: its learner, setup, and baseline scores.
- extends [[mnih2015human]]: splits DQN's fully connected head into two streams.
- related [[guo2014deep]]: cited among earlier deep Atari agents.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
