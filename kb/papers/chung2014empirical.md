---
id: chung2014empirical
title: Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling
authors: [Junyoung Chung, Caglar Gulcehre, KyungHyun Cho, Yoshua Bengio]
year: 2014
venue: NIPS 2014 Deep Learning and Representation Learning Workshop
url: https://arxiv.org/abs/1412.3555
arxiv: 1412.3555
doi:
pdf_sha256: ccdcd1eb8b52dcdf40d716d7ba234e861edb8ea913778b92a1628fbb86158685
tags: [recurrent-network, gru, lstm, gating, sequence-modeling, speech, music]
area: memory
area2:
status: read
read: 2026-12-05
---

# Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling

<!-- Copy read: arXiv v1 (9 pages, no appendix). Licence: arXiv's non-exclusive distribution licence
(abstract page); the note paraphrases and copies no figures. The venue is not printed in this copy;
it is from the comments line of https://arxiv.org/abs/1412.3555. -->

## TL;DR

Compares tanh, LSTM and GRU recurrent units at matched parameter counts on polyphonic music and raw
speech. Gated units beat tanh clearly on speech and only narrowly on music; neither GRU nor LSTM
wins overall.

## Problem

Plain recurrent networks (RNNs) are hard to train on long-term dependencies because gradients vanish
(mostly) or explode (rarely, severely) (Sec. 2, p. 2). Gated units are the architectural answer; the
newer GRU had not been compared with LSTM outside machine translation (Sec. 3.3, p. 5).

## Method

All three read one input x_t per step and update a fixed-size state (Sec. 2-3, pp. 2-4):
- tanh unit: h_t = g(W x_t + U h_{t-1}). The state is overwritten at every step (Eq. 2, p. 2).
- LSTM (the version of Graves 2013, with forget gate and peepholes) (Sec. 3.1, p. 3):
  - candidate c̃_t = tanh(W_c x_t + U_c h_{t-1});
  - forget gate f_t = σ(W_f x_t + U_f h_{t-1} + V_f c_{t-1}): how much old memory to keep (near 1
    keeps, near 0 erases);
  - input gate i_t = σ(W_i x_t + U_i h_{t-1} + V_i c_{t-1}): how much candidate to write (near 1
    writes, near 0 does not);
  - memory c_t = f_t c_{t-1} + i_t c̃_t (Eq. 4);
  - output gate o_t = σ(W_o x_t + U_o h_{t-1} + V_o c_t): how much memory to show (near 1 shows, near 0
    hides);
  - output h_t = o_t tanh(c_t). V_f, V_i, V_o are diagonal. The state is both c and h.
- GRU (Sec. 3.2, p. 4):
  - update gate z_t = σ(W_z x_t + U_z h_{t-1}); reset gate r_t = σ(W_r x_t + U_r h_{t-1});
  - candidate h̃_t = tanh(W x_t + U (r_t ⊙ h_{t-1})): r near 0 makes the candidate ignore the past
    state, r near 1 uses it;
  - state h_t = (1 − z_t) h_{t-1} + z_t h̃_t (Eq. 5): z near 0 keeps the old state,
    z near 1 replaces it with the candidate.
  - No separate memory cell and no output gate. The reset gate is applied before U, unlike Cho et
    al.'s original; the authors found both equally good in preliminary runs (footnote 1, p. 4).
- Why gating helps (Sec. 3.3, pp. 4-5): both can keep the old content and add to it rather than always
  overwriting it, so a feature can persist over many steps, and that path is a shortcut along which
  error flows back without passing through many bounded nonlinearities. That needs the LSTM forget
  gate near 1, or the GRU update gate z near 0 (so 1 − z near 1); the paper's "saturated at 1"
  (p. 5) fits the LSTM, not z in Eq. 5.
- Differences: LSTM controls how much memory is exposed and gates new content independently of
  forgetting; GRU exposes everything and ties writing to forgetting via z
  (write z, keep 1 − z) (Sec. 3.3, p. 5).
- Task: next-step density modelling by maximum likelihood. Music: Nottingham, JSB Chorales,
  MuseData, Piano-midi (93, 96, 105, 108-dimensional binary vectors, sigmoid outputs). Speech: two
  internal Ubisoft raw-audio sets, predicting the next 10 samples from 20, with a 20-component
  Gaussian mixture output; A has 7,230 sequences of length 500, B 800 of length 8,000 (Sec. 4.1, p. 5).
- Matched sizes: music LSTM 36 units (≈19.8k parameters), GRU 46 (≈20.2k), tanh 100 (≈20.1k);
  speech LSTM 195 (≈169.1k), GRU 227 (≈168.9k), tanh 400 (≈168.4k) (Table 1, p. 6).

## Assumptions

- A1: Models have approximately equal parameter counts (not equal state size or compute) (Sec. 4.2,
  Table 1, p. 6)
- A2: Models are kept small to avoid overfitting (about 20k parameters for music, 169k for speech)
  (Sec. 4.2, p. 6)
- A3: Training uses RMSProp with weight noise (std 0.075), gradient norm rescaled to 1 when larger,
  a learning rate chosen from 10 random candidates on validation, and early stopping (Sec. 4.2, p. 6)
- A4: The task is next-step sequence density modelling on polyphonic music and raw speech (Sec. 4.1,
  p. 5)
- A5: The LSTM has a forget gate and peephole connections, and the GRU applies the reset gate to
  h_{t-1} before the weight matrix (Sec. 3.1-3.2, pp. 3-4)

## Claims

- C1: Test negative log-probability (tanh / GRU / LSTM): Nottingham 3.13 / 3.23 / 3.20; JSB Chorales
  9.10 / 8.54 / 8.67; MuseData 6.23 / 5.99 / 6.23; Piano-midi 9.03 / 8.82 / 9.03
  [A1, A2, A3, A4, A5] (Table 2, p. 6)
- C2: On music GRU is best on every dataset except Nottingham (where tanh is best), but all three
  units perform closely [A1, A2, A3, A4, A5] (Sec. 5, Table 2, p. 6)
- C3: Test negative log-probability on speech (tanh / GRU / LSTM): Ubisoft A 6.44 / 3.59 / 2.70;
  Ubisoft B 7.62 / 0.88 / 1.26 [A1, A2, A3, A4, A5] (Table 2, p. 6)
- C4: Both gated units clearly outperform tanh on both speech datasets; LSTM is best on A and GRU on
  B [A1, A2, A3, A4, A5] (Sec. 5, p. 6)
- C5: On music (curves shown for Nottingham and MuseData) GRU progresses faster than the others both
  per update and in compute time [A1, A2, A3, A4, A5] (Sec. 5, Fig. 2, pp. 6-7)
- C6: On speech, tanh is much cheaper per update but progresses little per update and plateaus at a
  much worse level [A1, A2, A3, A4, A5] (Sec. 5, Fig. 3, pp. 7-8)
- C7: The results do not settle LSTM against GRU; the better gated unit may depend heavily on the
  dataset and task [A1, A2, A3, A4, A5] (Sec. 5, Sec. 6, p. 7)
- C8: Gated units often converge faster and tend to reach better solutions than tanh units
  [A1, A2, A3, A4, A5] (Sec. 5, p. 7)

## Implementation notes

- Authors' code: https://github.com/jych/librnn (source: footnote 3, p. 5; not opened by the reader).
- State carried between steps: LSTM keeps c and h (2 vectors of the hidden size), GRU and tanh keep
  h only (source: Sec. 3.1-3.2, pp. 3-4).
- Gradient clipping is global-norm rescaling to 1, after [[pascanu2013difficulty]] (source: Sec. 4.2,
  p. 6).
- Hidden state starts at 0 (source: Eq. 1, p. 2).
- Some libraries, PyTorch's GRU among them, define the update gate the other way round (z near 1
  keeps the old state); check before comparing gate values (source: assumption, from knowledge of
  the library, not checked).
- "U(−12, −6)" for the learning-rate candidates is read as a log-uniform range of exponents (source:
  assumption).

## Limitations / open questions

- The authors call the experiments preliminary: no ablation separates what each gate contributes
  (Sec. 6, p. 8).
- One number per model and dataset; no seeds, variance or significance tests (Table 2, p. 6).
- Inconsistency: the text says three polyphonic music datasets but lists and reports four (Sec. 1,
  Sec. 4.1, p. 1, p. 5).
- No task here measures how far back a unit can remember; "long-term" benefit is argued, not tested.
- Open question (reader): the speech task's lengths (500 and 8,000) are sequence lengths, not
  demonstrated memory spans.
- For game agents (reader's view): at inference either unit does fixed work per frame on a
  fixed-size state, and GRU's state is half of LSTM's at equal width; the paper measures neither
  inference latency nor control under partial observability.

## Related

- extends [[hochreiter1997long]]: evaluates a later LSTM variant (forget gate, peepholes) against
  GRU and tanh.
- uses [[pascanu2013difficulty]]: gradient norm clipping in training.
- related [[parisotto2020stabilizing]]: uses GRU-style gates inside a transformer for RL.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
