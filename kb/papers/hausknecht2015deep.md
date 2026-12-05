---
id: hausknecht2015deep
title: Deep Recurrent Q-Learning for Partially Observable MDPs
authors: [Matthew Hausknecht, Peter Stone]
year: 2015
venue: AAAI Fall Symposium 2015
url: https://arxiv.org/abs/1507.06527
arxiv: 1507.06527
doi:
pdf_sha256: f316b46c472f8a8a010820c58ce809cc519247fd22857c9a203578622bf4b968
tags: [drqn, lstm, dqn, partial-observability, experience-replay, atari]
area: memory
area2: rl-algorithms
status: read
read: 2026-12-05
---

# Deep Recurrent Q-Learning for Partially Observable MDPs

## TL;DR

DRQN swaps DQN's first fully connected layer for an LSTM and sees one frame per step. It roughly
matches 4-frame DQN on Atari and does far better on flickering Pong, but shows no systematic gain
on ten flickering games. Trained on clean games, it degrades less than DQN when frames drop.

## Problem

DQN maps a fixed stack of the last four screens to action values, so anything older is invisible
to it. A task needing more history, or with missing or noisy screens, is a POMDP for it (the
observation doesn't determine the state), and a Q-value computed from the observation can be
arbitrarily wrong (p. 1, p. 2).

Atari games are mostly not partially observable once four frames are stacked: the authors found
none of the 49 DQN games that was (they name Blackjack, unsupported by the emulator, as a game
that would be) (p. 3, footnote 1). So they make partial observability artificially (p. 3).

## Method

Background for a reader new to recurrent nets (not from this paper, which only names the LSTM;
this is the common forget-gate form):
- A recurrent net keeps a state that it updates once per time step with the same weights. At play
  time it reads only the new input and the state, so the cost and memory per step don't grow with
  episode length (unlike a transformer's growing key/value cache).
- LSTM, with input x_t (here the conv features of one frame), previous output h and cell c:
  forget gate f = sigmoid(W_f [x_t, h] + b_f) says how much of each cell entry to keep; input
  gate i = sigmoid(W_i [x_t, h] + b_i) how much new content to write; candidate
  g = tanh(W_g [x_t, h] + b_g) what to write; c_t = f * c + i * g; output gate
  o = sigmoid(W_o [x_t, h] + b_o) what to expose; h_t = o * tanh(c_t). `*` is elementwise.
- Why gates: a plain RNN h_t = tanh(W [x_t, h]) multiplies gradients by a Jacobian at every step
  back, so they tend to shrink or blow up exponentially. The LSTM's additive cell
  update with f near 1 carries values and gradients across many steps.

The paper's design:
- **Network:** one 84x84 single-channel frame, three convolutions (32 8x8 stride 4, 64 4x4 stride
  2, 64 3x3 stride 1), a 512-unit LSTM in place of DQN's first fully connected layer, then a
  linear layer giving 18 Q-values; trained end to end from scratch (Fig. 2, p. 2-3).
- **Q-learning:** DQN's replay memory, target network (copied every 10,000 iterations) and
  squared TD error (Eq. 4, p. 2).
- **Recurrent state in replay** (p. 3). Training unrolls the net over a sequence, and needs a
  state to start from. Two options:
  - *Bootstrapped sequential updates:* pick an episode, run from its start to its end, carrying
    the state. Correct state, but breaks DQN's random sampling.
  - *Bootstrapped random updates:* start at a random point, unroll a fixed number of steps, with
    the state zeroed. Random sampling is kept, but the zero start makes it harder to learn
    dependencies longer than the unroll.
  Both converged with similar performance on a set of games (no numbers given); all reported
  results use random updates. No burn-in and no stored state.
- **Unroll:** backpropagation through time over the last 10 steps, so 1-frame DRQN and 10-frame
  DQN see the same history in training (p. 4). The paper notes that LSTMs can generalise at test
  time to sequences longer than the training window, citing Karpathy et al. (footnote 3, p. 4).
- **Flickering games:** at each step the whole screen is shown or blanked, each with probability
  0.5 (p. 3).

## Assumptions

- A1: discrete actions with value-based Q-learning from replay (p. 2)
- A2: Atari 2600 games in ALE from screen pixels; the flickering ones are the nine games of
  Table 1 plus Pong (Table 3, p. 7, p. 4)
- A3: partial observability is whole-frame blanking, independent per step with a fixed
  probability (p. 3)
- A4: replay training starts each sequence from a zero LSTM state at a random point of an episode
  (p. 3)
- A5: training lasts 10 million iterations with replay size 400,000, ADADELTA, LSTM gradient
  clipping at 10 (App. C, p. 7)
- A6: the training unroll is 10 steps (p. 4)
- A7: pass timings are from a single GTX Titan Black with CuDNN and a fully optimised Caffe,
  averaged over 1000 passes (App. B, p. 7)

## Claims

- C1: With all frames visible, DRQN scores about the same as the authors' 4-frame DQN on average
  over nine games; it is significantly better on Frostbite (2875 ±535 vs 519 ±363) and Double
  Dunk (-2 ±7.8 vs -10 ±3.5), and significantly worse on Beam Rider (3269 ±1167 vs 6923 ±1027)
  [A1, A2, A4, A5, A6] (Table 1, p. 5, p. 4)
- C2: On Pong with each frame blanked with probability 0.5, 1-frame DRQN scores 12.1 ±2.2 and DQN
  -9.9 ±3.3, a significant difference [A1, A2, A3, A4, A5, A6] (Table 3, p. 7)
- C3: Across the ten flickering games there is no systematic improvement from recurrence: the
  significant differences are Pong (DRQN better) and Beam Rider (DQN better, 1685.6 vs 618)
  [A1, A2, A3, A4, A5, A6] (Table 3, p. 7, p. 6)
- C4: Recurrence over single frames is a viable alternative to stacking the same length of history
  at the input, but confers no systematic benefit over stacking when learning
  [A1, A2, A3, A4, A5, A6] (p. 4, p. 6, Abstract)
- C5: Policies trained on the normal games and evaluated with flickering keep more of their
  original score with DRQN than with DQN at every observation probability from 0.1 to 0.9
  (averaged over the nine games of Table 1; read off the plot, about 0.33 vs 0.24 at 0.1, 0.50 vs
  0.29 at 0.5 and 0.66 vs 0.58 at 0.9) [A1, A2, A3, A4, A5, A6] (Fig. 5, p. 5)
- C6: Trained on Flickering Pong, DRQN's score rises with the fraction of frames shown, reaching
  near-perfect play when every frame is visible (stated in the text; this version shows no figure
  or table for it) [A1, A2, A3, A4, A5, A6] (p. 6, Abstract)
- C7: Though each DRQN input is one frame, individual LSTM units detect events spanning time in
  Pong (a missed ball, paddle and wall bounces) [A2, A3, A6] (Fig. 3d, p. 4)
- C8: Sequential (carried state, from episode start) and random (zero state) updates both converge
  to similar performance on a set of games; no numbers are reported [A1, A2, A5] (p. 3)
- C9: On Beam Rider, putting the LSTM in place of the first fully connected layer did best of four
  variants: reported "percent improvement" 709% (replace), 533% (replace, plus ReLU), 418% (LSTM
  added after that layer) and 0% (added, plus ReLU) [A1, A2] (App. A, p. 7)
- C10: Feeding 4 stacked frames to the LSTM (unrolled 10) did not improve performance on the games
  examined, despite more parameters and training time [A1, A2, A5] (App. A, p. 7)
- C11: On a GTX Titan Black with Caffe, one forward pass takes 2.0 ms for the non-recurrent net
  and 2.4-2.5 ms for the LSTM net with 1 input frame (4.0 vs 3.8-4.4 ms with 4, 9.0 vs 8.3-9.4 ms
  with 10) [A7] (Table 2, p. 7, App. B, p. 7)
- C12: Backward-pass cost grows with the unroll: with 1 input frame 8.82 ms (non-recurrent), 18.2,
  77.3 and 204.5 ms (unroll 1, 10, 30); with 10 frames 26.7, 33.7, 180.5 and 491.1 ms, the last
  meaning over 56 days for 10 million iterations [A7] (Table 2, p. 7, App. B, p. 7)

## Implementation notes

- Evaluation: every 50,000 iterations, average of 10 episodes (source: App. C, p. 7)
- Optimiser: ADADELTA, learning rate 0.1, momentum 0.95; other settings as in Mnih et al. 2015
  (source: App. C, p. 7)
- ALE options: color averaging, minimal action set, death detection (source: App. C, p. 7)
- Significance: independent t-tests with Benjamini-Hochberg correction, P = .05 (source: footnote 5,
  p. 5)
- At play time carry (h, c) from step to step and zero it at episode start (source: assumption;
  the paper doesn't say how state is handled in evaluation)
- LSTM variant (forget gate, as under Method) is not stated (source: assumption)
- Code: the PDF says the source address was removed for blind review (source: App. C, p. 7)
- Licence of the copy read: arXiv non-exclusive distribution licence, arXiv v4; the PDF carries an
  AAAI 2015 copyright line (source: p. 1; arXiv abstract page, 2026-12-05)
- For game agents: with 1 input frame a forward pass takes 2.4-2.5 ms with the LSTM against 2.0 ms
  without (about 20-25% more), while backward cost grows with the unroll. Reading this as an
  affordable per-frame cost is the reader's inference (source: assumption, from Table 2, p. 7)
- Venue: AAAI Fall Symposium on Sequential Decision Making for Intelligent Agents (AAAI-SDMIA15),
  November 2015 (source:
  https://www.cs.utexas.edu/~pstone/Papers/bib2html/b2hd-SDMIA15-Hausknecht.html, 2026-12-05)

## Limitations / open questions

- The authors leave open why Pong and Frostbite in particular benefit from recurrence (p. 6).
- Pong is, in their words, an outlier among the games examined (p. 6).
- Count of Table 1 means (reader's recount): DRQN is above the authors' DQN on 3 of 9 games
  (Chopper Command, Double Dunk, Frostbite), only two significantly. In Table 3 its mean is higher
  on 4 of 10 (Asteroids, Bowling, Double Dunk, Pong).
- The authors' DQN differs a lot from Mnih et al.'s on some games (under half on Centipede and
  Chopper Command), though it beats the original on 5 of 9 (Table 1, p. 5, p. 4).
- Open question: how many frames the DQN of Table 3 and Fig. 5 stacks isn't stated there; the text
  discusses a 10-frame DQN for Flickering Pong (p. 3, p. 4).
- Open question: App. A's "percent improvement" has no stated baseline or score.
- Open question: the memory horizon tested is short; nothing probes dependencies beyond the
  10-step unroll, and blanked frames are a mild form of partial observability.
- Two appendices are both labelled "C" (p. 7).

## Related

- extends [[mnih2015human]]: DQN, whose first fully connected layer DRQN replaces with an LSTM.
- related [[ni2023decoupling]]: separates memory length from credit-assignment length in RL.
- related [[parisotto2020stabilizing]]: transformer memory for RL, compared against LSTMs.
- related [[pleines2025memorygym]]: benchmarks built to need long memory.
- related [[samsami2024mastering]]: state-space world model aimed at memory tasks.
- uses [[hochreiter1997long]]: the LSTM it cites for its recurrent layer; that original cell has no
  forget gate, unlike the form written under Method (the paper doesn't say which it runs).
- related: R2D2, Kapturowski et al. 2019 (not in the KB yet), on recurrent state in replay.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
