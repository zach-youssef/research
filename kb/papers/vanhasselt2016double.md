---
id: vanhasselt2016double
title: Deep Reinforcement Learning with Double Q-learning
authors: [Hado van Hasselt, Arthur Guez, David Silver]
year: 2016
venue: AAAI 2016 (read as arXiv v3)
url: https://arxiv.org/abs/1509.06461
arxiv: 1509.06461
doi:
pdf_sha256: a37336d7f35be5842740ef8e320bce03e725c03e56b7093afe98475c5c72e496
tags: [double-q-learning, double-dqn, overestimation, atari, evaluation-protocol, reward-clipping]
area: rl-algorithms
area2:
status: read
read: 2026-12-05
---

# Deep Reinforcement Learning with Double Q-learning

## TL;DR

Shows DQN overestimates action values on Atari and proposes Double DQN: the online network picks the
next action, the target network scores it. Scores and value accuracy improve, with no-op and human
starts; a retuned variant reaches 117% median human-normalised score (49 games, human starts).

## Problem

Q-learning's max uses the same values to select and evaluate an action, which favours overestimates.
It was unknown whether this happens often in practice (e.g. DQN on near-deterministic Atari), hurts
policies, and can be prevented at scale (Abstract, p. 1; Sec. Double Q-learning, p. 2).

## Method

Sections are unnumbered and are named here.
- DQN target: Y = R + gamma max_a Q(S', a; theta^-), theta^- copied from theta every tau steps, with
  uniform experience replay (Eq. 3, p. 2).
- Double Q-learning: Y = R + gamma Q(S', argmax_a Q(S', a; theta); theta') with two weight sets
  (Eq. 4, p. 2).
- Double DQN: the same with theta' replaced by the DQN target network theta^-; the target update
  stays a periodic copy; nothing else changes and no network is added (p. 4).
- Theory and illustrations: a lower bound on max-overestimation (Thm. 1, p. 2), bandit-like noise
  (Fig. 1, p. 3) and polynomial fits over a 1-D state with 10 actions (Fig. 2, p. 4).

**Atari setup** (later baselines reuse parts of it):
- Preprocessing and network of [[mnih2015human]]: 84x84x4 grayscale input; convolutions 32 8x8
  stride 4, 64 4x4 stride 2, 64 3x3 stride 1; 512 ReLU units; linear Q outputs; about 1.5M
  parameters. Action repeated for 4 frames; rewards clipped to [-1, 1] (pp. 8-9, p. 4).
- RMSProp (momentum 0.95), learning rate 0.00025, gamma 0.99, target period 10,000 steps, 50M steps
  (200M frames), 1M replay, minibatch 32 every 4 steps, epsilon 1 to 0.1 over 1M steps. Evaluated
  every 1M steps; the best policy is kept (p. 9).
- **No-op starts:** up to 30 no-op actions, then 5 minutes of emulator time (18,000 frames), epsilon
  0.05, mean of 100 episodes; 49 games (pp. 5-6).
- **Human starts:** 100 start points per game from a human expert's play (Nair et al. 2015), up to
  108,000 frames (30 min at 60 Hz) including the part before the start point; only rewards after it
  count (p. 6).
- **Tuned Double DQN:** target copied every 30,000 (was 10,000), training epsilon 0.01 (was 0.1),
  evaluation epsilon 0.001, one bias shared by all actions in the top layer (p. 6).
- Normalised score = (agent - random) / (human - random); random and human values are those of
  Mnih et al. 2015 (Eq. 5, p. 6).

**Summary results** (reader's recount from Tables 4 and 6 agrees to within 0.1 points):

| Condition | Games | | DQN | Double DQN | Double DQN (tuned) |
|---|---|---|---|---|---|
| No-op, 5 min (Table 1, p. 5) | 49 | median | 93.5% | 114.7% | not reported |
| | | mean | 241.1% | 330.3% | not reported |
| Human starts, 30 min (Table 2, p. 6) | 49 | median | 47.5% | 88.4% | 116.7% |
| | | mean | 122.0% | 273.1% | 475.2% |

Per-game raw scores: no-op Table 3 (p. 10), human starts Table 5 (p. 12, 57 games, DQN for 49).
Video Pinball rows (random / human / DQN / Double DQN [/ tuned]): no-op 16256.90 / 17297.60 /
42684.07 / 70009.00; human starts 20452.0 / 15641.10 / 20228.1 / 148883.6 / 367823.7.

## Assumptions

- A1: actions are discrete, with one network output per action (p. 2)
- A2: in the state considered all true optimal action values are equal, and the estimates' errors sum
  to zero over actions with mean square C > 0 (Thm. 1, p. 2)
- A3: estimation errors are independent and uniform in [-1, 1], with equal true values for all actions
  (p. 3, p. 8)
- A4: Atari 2600 through ALE, which is deterministic with a fixed starting point per game; one agent
  trained per game from pixels with shared hyperparameters (p. 1, p. 4, p. 6)
- A5: training follows Mnih et al. 2015: rewards clipped to [-1, 1], 4-frame action repeat, 200M
  frames, gamma 0.99, best evaluated policy kept (pp. 8-9)
- A6: no-op evaluation: up to 30 no-ops, 5 minutes, epsilon 0.05, 100 episodes (pp. 5-6)
- A7: human-start evaluation: 100 human-expert start points, up to 108,000 frames (p. 6)
- A8: tuned settings: target period 30,000, training epsilon 0.01, evaluation epsilon 0.001, shared
  output bias (p. 6)

## Claims

- C1: Overestimation can occur whenever action values are inaccurate, whatever the source of the
  error (noise, function approximation, non-stationarity), so it may be common in learning [A1]
  (p. 1, p. 2)
- C2: Under A2 with m >= 2 actions, max_a Q(s,a) >= V*(s) + sqrt(C/(m-1)); the bound is tight, and
  the lower bound on Double Q-learning's absolute error is zero [A1, A2] (Thm. 1, p. 2, p. 8)
- C3: With independent uniform errors in [-1, 1], the expected overestimation of the max is
  (m-1)/(m+1), which grows with the number of actions m [A1, A3] (p. 3, p. 8)
- C4: With standard normal errors, the single-update bias of the max grows with the number of actions
  (2 to 1024, 100 repetitions) while a double estimator with an independent second set is unbiased
  [A1] (Fig. 1, p. 3)
- C5: In a deterministic 1-D example with polynomial fits to exact samples, the max overestimates by
  0.61, 0.47 and 3.35 on average over states, against -0.02, +0.02 and -0.02 for the double
  estimate; the more flexible degree-9 fit overestimates most [A1] (Fig. 2, p. 4, p. 3)
- C6: DQN's value estimates exceed the true discounted values of its final policy, in some games by
  a lot, in all 49 games tested (six seeds in the six plotted games) [A4, A5] (Fig. 3, p. 5)
- C7: Double DQN's value estimates are much closer to its policy's true values, and that true value is
  often higher than DQN's [A4, A5] (Fig. 3, p. 5)
- C8: In Wizard of Wor and Asterix DQN's score drops as its value estimates blow up, and Double DQN
  learns much more stably (six seeds) [A4, A5] (Fig. 3, p. 5)
- C9: No-op starts, 49 games: Double DQN with DQN's hyperparameters raises median normalised score
  from 93.5% to 114.7% and mean from 241.1% to 330.3% [A4, A5, A6] (Table 1, p. 5)
- C10: Human starts, 49 games: median 47.5% (DQN), 88.4% (Double DQN), 116.7% (tuned); mean 122.0%,
  273.1%, 475.2% [A4, A5, A7, A8] (Table 2, p. 6)
- C11: Each tuned change improved performance and together they are clearly better, except that the
  lower training epsilon seemed to hurt Tennis (no ablation numbers) [A4, A5, A7, A8] (p. 6,
  footnote 3)
- C12: Double DQN is more robust than DQN to human starts, suggesting its solutions do not just
  exploit the emulator's determinism [A4, A5, A7] (p. 7)
- C13: Double DQN gets these gains with DQN's architecture, no extra network or parameters, and
  minimal extra computation [A1] (p. 4, p. 7)

## Implementation notes

- Pooling over frames, frame skipping details, life-loss handling, action set, loss/TD-error
  clipping and RMSProp's other constants are not restated (source: [[mnih2015human]])
- Terminal transitions use the reward alone as target (source: assumption; Wang et al. 2016, arXiv 1511.06581, Alg. 1, p. 11, states this for Double DQN)
- Evaluation epsilon for untuned agents under human starts is not stated; 0.05 as for no-ops is a
  guess (source: assumption)
- Tuned target period: the text says "frames" (p. 6) while the appendix counts tau = 10,000 in steps
  (p. 9); read as 30,000 agent steps (source: assumption)
- Licence: arXiv non-exclusive distribution licence 1.0; the PDF carries AAAI copyright; this note
  paraphrases and quotes numbers only (source: https://arxiv.org/abs/1509.06461, p. 1)

## Limitations / open questions

- Double DQN is not fully decoupled: the target network is a stale copy of the online one (p. 4).
- The no-op comparison uses hyperparameters tuned for DQN, not Double DQN (p. 6).
- Atari scores report no variance; only the six games of Fig. 3 use several seeds (reader's
  observation).
- Internal inconsistency: the value estimate formula writes argmax where max is meant (p. 4).
- Internal inconsistency: Eq. 5 has no absolute value, but Video Pinball's human-start human score
  (15641.1) is below random (20452.0); Table 6 (p. 13) divides by |human - random| (reader's check
  of all rows of Tables 4 and 6), so -4.65% for DQN there means slightly below random.
- Human and random scores differ between the no-op and human-start tables, and from those of
  Wang et al. 2016's no-op table (arXiv 1511.06581) for several games (e.g. Asteroids human 13156.70 vs 47388.7;
  Video Pinball human 17297.60 vs 17667.9), so normalised scores across these papers don't compare
  directly (reader's observation, p. 10).
- Gorila's figures are quoted but not tabled, as its setup differs (p. 6).

## Related

- extends [[mnih2015human]]: changes only DQN's bootstrap target (then retunes four settings).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
