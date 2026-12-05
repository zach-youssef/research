---
id: guo2014deep
title: Deep Learning for Real-Time Atari Game Play Using Offline Monte-Carlo Tree Search Planning
authors: [Xiaoxiao Guo, Satinder Singh, Honglak Lee, Richard Lewis, Xiaoshi Wang]
year: 2014
venue: NIPS 2014
url: https://proceedings.neurips.cc/paper_files/paper/2014/hash/88bf0c64edabeeb913c378227beef8f9-Abstract.html
arxiv:
doi:
pdf_sha256: 6297cd013670f55d4f8192d8d4808373b005503f74f9162199c6acf05dc51264
tags: [distillation, policy-distillation, imitation-learning, atari, mcts, uct, dagger, real-time]
area: game-agents
area2: rl-algorithms
status: read
read: 2026-12-05
---

# Deep Learning for Real-Time Atari Game Play Using Offline Monte-Carlo Tree Search Planning

<!-- Read: the NeurIPS proceedings PDF, all 9 pages (no appendix; no supplement linked on the
landing page). The landing page states no licence; this note paraphrases. -->

## TL;DR

Trains per-game DQN-sized CNNs offline to copy a slow UCT planner that reads emulator state. The
action classifier beats 2013 DQN on 6 of 7 Atari games; labelling its own states (DAgger-style)
helps on 4. At the same 5% random actions every CNN stays below the planner on every game.

## Problem

Model-free pixel agents such as DQN act in about 1e-4 s but score far below UCT planning, which
needs the emulator's internal state and takes seconds per action; the emulator runs at 60 frames
per second in real time (Sec. 3, pp. 3-4). Goal: a better real-time general Atari agent
(Abstract, p. 1).

## Method

- **Teacher:** UCT on the true emulator state, exploration constant 1 (Sec. 3, p. 3), depth 300 and 10,000
  trajectories per decision; Pong 500 trajectories, Enduro depth 400. Chosen so UCT outscores DQN
  while experiments stay affordable (Sec. 4.1, p. 4).
- **Student:** the DQN-workshop CNN, one per game: 84×84×4 input, 16 8×8 filters stride 4, 32 4×4
  filters stride 2, 256-unit hidden layer, one output per valid action (Sec. 4.3, Fig. 1, p. 5).
- **UCTtoRegression (UCR):** 800 UCT-played games; regress last-4-frames to UCT's action values
  (Sec. 4.2, p. 4).
- **UCTtoClassification (UCC):** the same data; multinomial classification of UCT's greedy action
  (Sec. 4.2, p. 4).
- **UCTtoClassification-Interleaved (UCC-I):** train on 200 UCT-played games; then the CNN plays
  200 more (5% random actions), UCT labels every visited state, the data are aggregated and the
  CNN retrained; repeat until 800 games. A special case of DAgger with β1 = 1, βi = 0 for i > 1
  (Sec. 4.2, pp. 4-5, footnote 1).
- **Frames:** grayscale, crop 160×160, downsample to 84×84, mean-subtract, scale to [-1, 1],
  shuffle. Act every 4th frame (3rd for Space Invaders), repeating the action in between. UCT uses
  unclipped rewards (Sec. 4.2-4.3, p. 5).

## Assumptions

- A1: The teacher can read the full emulator state and use the emulator as a perfect model, with
  deterministic transitions apart from the initial state (Sec. 3, p. 3)
- A2: The game can be paused or slowed so that the teacher, taking seconds per action, labels
  states offline (Sec. 3-4.1, pp. 3-4)
- A3: Discrete actions, at most the 18 joystick actions (Sec. 3, p. 3)
- A4: One student per game, trained on that game's data only (Sec. 4.2, p. 4)
- A5: Seven Atari games (Beam Rider, Breakout, Enduro, Pong, Q*bert, Seaquest, Space Invaders) in
  ALE with frame skip 4 (3 for Space Invaders) (Sec. 4.2, Table 1, pp. 5-6)
- A6: Evaluation randomness is only the random initial state plus any random actions; no sticky
  actions or action delay (reader's inference, Sec. 3, p. 3)
- A7: The UCT settings are large enough that the teacher clearly outscores the baseline on the
  games used (Sec. 4.1, p. 4)

## Claims

- C1: Scores with 5% random actions, for B.Rider / Breakout / Enduro / Pong / Q*bert / Seaquest /
  S.Invaders (standard errors in parentheses). UCC: 5342 (20) / 175 (5.63) / 558 (14) / 19 (0.3) /
  11574 (44) / 2273 (23) / 672 (5.3), above DQN's 4092 / 168 / 470 / 20 / 1952 / 1705 / 581 on all
  but Pong [A1, A2, A3, A4, A5, A6, A7] (Table 1, Sec. 5, p. 6)
- C2: UCC-I scores 5388 (4.6) / 215 (6.69) / 601 (11) / 19 (0.14) / 13189 (35.3) / 2701 (6.09) /
  670 (4.24) in the same game order and conditions [A1, A2, A3, A4, A5, A6, A7] (Table 1, p. 6)
- C3: With 800 games of data each, labelling student-visited states (UCC-I) significantly
  outperforms teacher-only data (UCC) on Breakout, Enduro, Q*bert and Seaquest; the two are similar
  on B.Rider, Pong and S.Invaders [A1, A2, A3, A4, A5, A6, A7] (Sec. 5, Table 1, pp. 6-7)
- C4: Without exploration, scores are UCC-greedy 5676 / 269 / 692 / 21 / 19890 / 2760 / 680 and
  UCC-I-greedy 5702 / 380 / 741 / 21 / 20025 / 2995 / 692; greedy UCC beats 5%-random UCC on every
  game, by large percentages on Breakout, Enduro, Q*bert and Seaquest
  [A1, A2, A3, A4, A5, A6, A7] (Table 1, Sec. 5, p. 6)
- C5: Best-episode scores are DQN 5184 / 225 / 661 / 21 / 4500 / 1740 / 1075, UCC 10514 / 351 /
  942 / 21 / 29725 / 5100 / 1200 and UCC-I 10732 / 413 / 1026 / 21 / 29900 / 6100 / 910
  [A1, A2, A3, A4, A5, A6, A7] (Table 1, p. 6)
- C6: The offline UCT teacher (5% random actions) scores 7233 / 406 / 788 / 21 / 18850 / 3257 /
  2354, above every real-time agent's 5%-random mean on every game [A1, A2, A5, A6, A7]
  (Table 2, Table 1, p. 6)
- C7: The regression student (UCR) scores 2405 (12) / 143 (6.7) / 566 (10.2) / 19 (0.3) / 12755
  (40.7) / 1024 (13.8) / 441 (8.1); the authors conclude classification of UCT's action was better
  than regression of its action values, at least in these experiments
  [A1, A2, A3, A4, A5, A6, A7] (Table 1, Sec. 5-6, p. 6, p. 8)
- C8: The CNN takes about 1e-4 s to select an action, while UCT takes seconds on the same computer
  (hardware not described) [A5, A7] (Sec. 3, p. 3)
- C9: Generating 800 UCT games takes a few days per game on a recent multicore computer
  [A1, A5, A7] (Sec. 4.1, p. 4)
- C10: Preliminary, Enduro only: doubling to 1600 teacher-labelled games (batches of 200) raises
  UCC from 558 to 581 and UCC-I from 601 to 670 [A1, A2, A3, A4, A5, A6, A7] (Sec. 5, p. 7)
- C11: The student inherits the teacher's blind spots: on Seaquest UCC often does not move to save
  divers, which the authors attribute to the payoff lying beyond UCT's planning depth, and they say
  UCC-I has the same defect [A1, A4, A7] (Sec. 5, Fig. 4, p. 8)

## Implementation notes

- Optimiser, learning rate, minibatch size, epochs per round and whether each UCC-I round trains
  from scratch or warm-starts are not given (source: Sec. 4, pp. 4-5, absent).
- Number of evaluation episodes behind the means and "best" scores is not given (source: Sec. 5,
  p. 6, absent).
- The text calls both conv nonlinearities "rectifier (tanh)" and the dense units "rectifier (max)";
  Fig. 1 labels tanh, tanh, max(0, x). Follow the figure (source: Sec. 4.3, Fig. 1, p. 5; the
  reading is an assumption).
- UCT discount factor is not given (source: assumption that one must be chosen; Sec. 3, p. 3 says
  the sum is discounted).
- Which random-start protocol evaluation used is not described (source: Sec. 5, p. 6, absent).

## Limitations / open questions

- The teacher needs emulator state and is far from real time (Sec. 6, p. 8).
- The DQN baseline is the 2013 workshop version, not the 2015 journal version; its numbers are copied from
  that paper, not rerun (reference 16, Sec. 5, p. 6, p. 9).
- The text says UCC "competes well with or significantly outperforms" UCR, but Table 1 has UCR
  above UCC on Q*bert (12755 vs 11574) and Enduro (566 vs 558) (p. 6).
- The text says UCC-I's advantage also holds for the best and greedy rows, but UCC-I-best is below
  UCC-best on S.Invaders (910 vs 1200) (Table 1, Sec. 5, pp. 6-7).
- Reader's arithmetic from Tables 1 and 2: UCC-I's 5%-random mean is 28.5% (S.Invaders) to 90.5%
  (Pong) of UCT's; the others are B.Rider 74.5, Breakout 53.0, Enduro 76.3, Q*bert 70.0,
  Seaquest 82.9%.
- Greedy students exceed the 5%-random UCT on Q*bert (UCC 19890, UCC-I 20025 vs 18850) and tie it
  on Pong (21); not like-for-like, since no greedy UCT is reported (Table 1, Table 2, Sec. 5, p. 6).
- Latency is a single order-of-magnitude figure; no comparison against the 60 Hz frame budget on
  stated hardware (Sec. 3, p. 3).
- Open question: UCC-I mixes more data rounds with student-state labelling; how much of C3 would
  survive with partly random teacher play as the control?
- Open question: would soft targets (visit counts or action values as a distribution) beat the hard
  argmax label?

## Related

- uses [[ross2011reduction]]: UCC-I is a special case of DAgger (Sec. 4.2, footnote 1, p. 5).
- related [[krizhevsky2012imagenet]]: cited as deep-learning progress on perception
  (Sec. 1, Sec. 2, pp. 1-2).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
