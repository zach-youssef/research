---
id: hochreiter1997long
title: Long Short-Term Memory
authors: [Sepp Hochreiter, Jürgen Schmidhuber]
year: 1997
venue: Neural Computation 9(8) journal article
url: https://sferics.idsia.ch/pub/juergen/lstm.pdf
arxiv:
doi:
pdf_sha256: 78c2c35769a10494615890b741a0418ac07d3225668f504c5987f8967a310d80
tags: [lstm, recurrent-network, gating, vanishing-gradient, long-time-lag, sequence-modeling]
area: memory
area2:
status: read
read: 2026-12-05
---

# Long Short-Term Memory

<!-- Copy read: the authors' preprint on Schmidhuber's IDSIA server (32 pages, headed "Neural
Computation 9(8):1735-1780, 1997"); page numbers here are this PDF's, not the journal's. No DOI is
printed, so none is recorded. No licence is stated; the note paraphrases and copies no figures. -->

## TL;DR

The original LSTM: a linear memory cell with a fixed self-loop of weight 1 lets error flow back
unchanged, with learned input and output gates to guard it. On synthetic tasks it bridges lags up to
1000 steps where BPTT and RTRL fail, at O(weights) cost per step. This version has no forget gate.

## Problem

A recurrent network (RNN) keeps a state vector and updates it once per input step with the same
weights, so earlier inputs can only matter through that state. Training it by backpropagation
through time (BPTT) or real-time recurrent learning (RTRL) multiplies the error signal by roughly
(activation slope × weight) at every step back, so it blows up or vanishes exponentially with the
lag, and long dependencies are learned very slowly or not at all (Sec. 1, Sec. 3.1, pp. 1, 3-5).
For a reader coming from transformers: there is no attention over past tokens here; whatever must be
remembered has to survive in a fixed-size state through every intermediate step.

## Method

- Starting point, the "constant error carrousel" (CEC): one linear unit with a self-connection of
  weight 1.0, so its value and its backward error pass through each step unchanged (Sec. 3.2, pp. 5-6).
- A bare CEC has two conflicts: the same input weight must both write and protect the stored value,
  and the same output weight must both read it and keep it from disturbing others (Sec. 3.2, p. 6).
- Memory cell = CEC plus two multiplicative gates, each a sigmoid in [0, 1] of a weighted sum of the
  previous step's unit activations (Sec. 4, pp. 6-7; App. A.1, Eq. 3-9, p. 24). In today's notation:
  - input gate i_t decides how much of the new candidate g(net_c) is written (near 1 writes it,
    near 0 leaves the memory as it was);
  - cell state s_t = s_{t-1} + i_t · g(net_c), starting at 0: the long-term memory, which changes
    only by addition (of positive or negative amounts); nothing multiplies it down, so there is no
    forget gate;
  - output gate o_t decides how much of the state is exposed (near 1 shows it, near 0 hides it):
    cell output y = o_t · h(s_t), which is what other units (and the next step's gates) see.
  - g squashes to [-2, 2], h to [-1, 1] (Eq. 4-5, p. 24); experiments 2a and 2b instead use a g in
    [0, 1], the identity for h and no output gate (p. 13, Table 10, p. 21).
- Why it helps vanishing gradients: along the state path ∂s_t/∂s_{t-1} ≈ 1, so error stays the same
  size over any number of steps; it is scaled only where it enters and leaves the cell (App. A.2,
  Eq. 35, Eq. 41, pp. 28-30). Exploding error along that path is excluded for the same reason (p. 2).
- Cells sharing one input and one output gate form a "memory cell block" (Sec. 4, p. 8). Networks are
  one input, one recurrently connected hidden (cells and gates) and one output layer (p. 8).
- Learning: an RTRL variant with truncated gradients. Errors reaching a cell's or gate's net input
  update the incoming weights but are not propagated further back in time; only the CEC carries error
  across steps (Sec. 4, p. 8; App. A.1, pp. 24-27).
- Two practical fixes (a negative bias makes a gate start nearly closed): on the output gate it
  keeps cells from being used as mere bias units early on, so they are "allocated" one by one (or
  cells are added when error stops falling); on the input gate it limits drift of s when inputs are
  mostly one sign (Sec. 4, pp. 8-9).

## Assumptions

- A1: The gradient is truncated: error leaving a memory cell or gate through its net input is not
  propagated further back in time (Sec. 4, App. A.1, p. 8, p. 24)
- A2: Tasks are synthetic sequence tasks with small, mostly symbolic or 1-2 dimensional inputs, and
  small networks (reader's inference, Sec. 5, pp. 11-20)
- A3: Training is on-line, units are logistic sigmoids, and activations are reset after each sequence
  (Sec. 5, p. 10)
- A4: The task can be learned incrementally: storing one relevant input already reduces the expected
  error (unlike delayed XOR) (Sec. 6, p. 22)
- A5: Standard fully recurrent nets with logistic sigmoid units (Sec. 3.1, pp. 3-4)

## Claims

- C1: In BPTT/RTRL the error scaling over q steps is a sum of products of q (activation slope ×
  weight) factors, so it can grow or shrink exponentially in q; with logistic sigmoids (slope at most
  0.25) it tends to vanish while absolute weights are below 4.0 [A5] (Sec. 3.1, Eq. 2, pp. 3-4)
- C2: Under the truncated rule, error inside a memory cell's CEC is neither amplified nor attenuated
  over any number of steps; it is scaled only on entering and leaving the cell [A1] (App. A.2,
  Eq. 35, Eq. 41, pp. 28-30)
- C3: LSTM's update cost is O(1) per weight and time step (O(W) per step, as BPTT for a fully
  recurrent net), and its storage is O(W), independent of sequence length: unlike full BPTT it is
  local in space and time [A1] (Sec. 4, App. A.1, p. 8, pp. 27-28)
- C4: Embedded Reber grammar: LSTM succeeds in 97-100% of 30 trials in each of 5 settings (2 failures
  in 150), after 8,440-39,740 sequence presentations; recurrent cascade-correlation 50% after
  182,000, an Elman net 0% (over 200,000), RTRL "some fraction" after 25,000-173,000 (baseline
  numbers taken from earlier papers) [A1, A2, A3] (Table 1, Sec. 5.1, pp. 12-13)
- C5: On the embedded Reber grammar fast learning was not achieved without output gates (no numbers
  given) [A1, A2, A3] (Sec. 5.1, p. 12)
- C6: Noise-free lag p = 100 (task 2a, 18 trials): LSTM 100% success after 5,040 sequences; the
  neural sequence chunker 33% after 32,400; BPTT and RTRL 0% within 5,000,000. RTRL also gets 0% at
  p = 10, and 22-78% at p = 4 [A1, A2, A3, A4] (Table 2, Sec. 5.2, pp. 13-14)
- C7: With the filler made random so it cannot be compressed (task 2b), the chunker, BPTT and RTRL
  fail; LSTM always succeeds, at p = 100 after 5,680 sequences on average [A1, A2, A3, A4]
  (Sec. 5.2, p. 14)
- C8: Task 2c (20 trials per setting), minimal lag q + 1 with random distractors: when the number of
  distractor symbols p grows with q (p = q), sequences to success rise only from 30,000 (q = 50) to
  31,000, 33,000, 38,000 and 49,000 (q = 100, 200, 500, 1000) [A1, A2, A3, A4]
  (Table 3, Sec. 5.2, p. 15)
- C9: At q = 1000, more frequent distractors slow learning: with p = 500, 200, 100, 50 (q/p = 2, 5,
  10, 20) success takes 49,000, 75,000, 135,000 and 203,000 sequences [A1, A2, A3, A4]
  (Table 3, Sec. 5.2, p. 15)
- C10: Signal and noise on one input line (tasks 3a, 3b, 10 trials, 102 weights): LSTM solves
  sequences of minimal length 100 and 1000, in about 27,000-485,000 presentations; the authors note
  that random weight guessing solves 3a faster than LSTM, and that 3a and 3b (unlike 3c) can be
  solved quickly by guessing [A1, A2, A3, A4]
  (Table 4, Table 5, Table 6, Sec. 5.3, pp. 15-17)
- C11: With noisy real-valued targets (task 3c, T = 100) LSTM learns the conditional expectation:
  misclassified fraction 0.00558 (N = 3) and 0.00441 (N = 1), mean distance to the expected target
  0.014 and 0.012, after 269,650 and 565,640 presentations [A1, A2, A3, A4]
  (Table 6, Sec. 5.3, p. 17)
- C12: Adding problem (sum two marked real values, 93 weights, 10 trials): minimal lags 50, 250, 500
  are solved after 74,000, 209,000 and 853,000 sequences with 1, 0 and 1 errors in 2560 test
  sequences, with no harmful state drift even though all units were biased to induce it
  [A1, A2, A3, A4] (Table 7, Sec. 5.4, pp. 17-18)
- C13: Multiplication problem (minimal lag 50): 139 of 2560 test errors (MSE 0.0223) after 482,000
  sequences, and 14 of 2560 (MSE 0.0139) after 1,273,000, so it also solves a task the CEC's
  summation does not solve by itself [A1, A2, A3] (Table 8, Sec. 5.5, pp. 18-19)
- C14: Temporal order of widely separated symbols: two symbols (4 classes) solved after 31,390
  sequences with 1 of 2560 test errors (20 trials); three symbols (8 classes) after 571,100 with 2 of
  2560 (10 trials) [A1, A2, A3] (Table 9, Sec. 5.6, pp. 19-20)
- C15: In a few experiments with the full (non-truncated) gradient there was no significant
  difference from truncated LSTM, because outside the CECs error tends to vanish quickly [A2, A3]
  (Sec. 6, p. 22)
- C16: Truncated LSTM will not easily solve strongly delayed XOR, where storing only one of the two
  inputs does not reduce the error [A1] (Sec. 6, p. 22)
- C17: LSTM works over a broad range of learning rate and input/output gate biases, with no apparent
  need for fine tuning [A1, A2, A3] (Sec. 6, p. 23)

## Implementation notes

- Cell equations, activation functions and the full truncated update rule (source: App. A.1,
  pp. 23-27).
- Initial weights in [-0.2, 0.2] for experiments 1-2 and [-0.1, 0.1] for 3-6 (source: Sec. 5, p. 10).
- Learning rates 0.01 to 1.0 by task; gate biases per task, e.g. -3, -6 on the input gates for the
  adding problem (source: Table 10, p. 21).
- Within a time step: set inputs, then update hidden units (gates, cells), then outputs (source:
  Sec. 5, p. 10).
- Later LSTMs add a forget gate that multiplies s_{t-1}; to reproduce this paper, leave it out
  (source: assumption about later practice; the forget gate is not in this paper).

## Limitations / open questions

- Delayed XOR and 500-bit parity are hard for truncated LSTM; precise step counting (99 vs. 100
  steps ago) needs an extra mechanism (Sec. 6, p. 22).
- Gates add units: up to a factor of 9 more weights than a plain RNN with the same number of hidden
  units in the fully connected case (Sec. 6, p. 22).
- The state s is only ever changed by addition and can drift; the paper's remedy is initial bias,
  and activations are reset between sequences (Sec. 4, Sec. 5, p. 9, p. 10). Open question (reader):
  a game agent's stream has no such reset, which this paper does not test.
- All tasks are artificial; real-world data is left to future work (Sec. 7, p. 23).
- Some baselines are quoted from other papers with estimated weight counts (Table 1, p. 13).
- Inconsistency: the caption of Table 10 gives h the range [-2, 2] and g2 [-1, 1], the reverse of
  Eq. 4-5 and the experiment text (p. 12, p. 21, p. 24).
- For game agents (reader's view): the paper's C3 is about training cost; at inference the same
  structure means a fixed-size state and fixed work per frame, however long the episode. Nothing
  here tests partial observability in control, which the introduction only names as an application
  (Sec. 1, p. 1).

## Related

- related [[vaswani2017attention]]: the Transformer replaces recurrence with attention over the whole
  sequence.
- related [[parisotto2020stabilizing]]: GTrXL adds gates to a transformer used as RL memory and
  compares it with LSTM agents.
- related [[ni2023decoupling]]: tests LSTM against transformer agents on memory length and credit
  assignment in POMDPs.
- related [[bulatov2022recurrent]]: carries memory tokens recurrently between transformer segments.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
