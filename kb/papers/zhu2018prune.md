---
id: zhu2018prune
title: "To prune, or not to prune: exploring the efficacy of pruning for model compression"
authors: [Michael H. Zhu, Suyog Gupta]
year: 2018
venue: ICLR 2018 workshop (arXiv v2 read)
url: https://arxiv.org/abs/1710.01878
arxiv: 1710.01878
doi:
pdf_sha256: a0e6eb4f42fcc86638f127e43827ddfbfb4515028f91db9f4aaa77059a5280c0
tags: [model-compression, pruning, unstructured-pruning, gradual-pruning, sparsity, mobilenet, recurrent-network]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# To prune, or not to prune: exploring the efficacy of pruning for model compression

## TL;DR

Gradual magnitude pruning during training on a cubic sparsity schedule. At comparable non-zero
parameter counts, large pruned (sparse) CNN and LSTM models are more accurate than smaller dense
ones, up to about 10x fewer non-zeros at small loss. No latency or energy is measured.

## Problem

For on-device inference under a bound on model memory, which gives the more accurate model: training a
large network and pruning it to few non-zeros ("large-sparse"), or training a narrower dense one
("small-dense")? (Sec. 1, p. 2). Earlier gradual schemes needed per-layer thresholds and two-phase
slopes to be chosen (Sec. 2, p. 2).

## Method

- Each pruned layer gets a binary mask. The smallest-magnitude weights are masked until the target
  sparsity is reached; masked weights are not updated by back-propagation (Sec. 3, p. 3).
- Sparsity rises from s_i (usually 0) to s_f over n pruning steps, starting at training step t0, every
  Δt steps: s_t = s_f + (s_i − s_f)(1 − (t − t0)/(nΔt))³. Masks are frozen once s_f is reached
  (Eq. 1, Sec. 3, p. 3).
- Pruning starts after a few epochs of training or from a pretrained model. n depends on the learning
  rate schedule: pruning must happen while the rate is still high enough to recover, but not so high
  that weights have not settled (Sec. 3, p. 4).
- Comparisons: InceptionV3 and MobileNet (ImageNet), 2-layer LSTM language models (Penn Tree Bank),
  and a GNMT-style translation model (WMT16 English–German both ways) (Sec. 3-4, pp. 4-8).
- Small-dense baselines are narrower: MobileNet width multipliers, fewer LSTM units (Sec. 4, pp. 5-7).

## Assumptions

- A1: weights are pruned individually (unstructured), by magnitude, gradually during training with
  the cubic schedule of Eq. 1 (Sec. 3, p. 3)
- A2: model cost is memory: non-zero parameter count, or bytes including sparse indices; speed and
  energy are not measured (Sec. 1, p. 2, Sec. 5, p. 9)
- A3: weights are 32-bit floating point; no quantization (Sec. 5, p. 9)
- A4: the tasks are supervised image classification, language modelling and machine translation
  (reader's inference, Sec. 4, pp. 5-8)

## Claims

- C1: Varying the pruning frequency Δt between 100 and 1000 training steps had negligible effect on
  final quality (reported as experience, no numbers) [A1] (Sec. 3, p. 3).
- C2: Pruning needs the learning rate schedule matched to it: with a very small rate the network
  cannot recover from pruning, with a very high one weights are pruned before they have converged
  [A1] (Sec. 3, p. 4).
- C3: InceptionV3 at 0%, 50%, 75%, 87.5% sparsity (27.1M, 13.6M, 6.8M, 3.3M non-zeros): top-1 78.1,
  78.0, 76.1, 74.6; top-5 94.3, 94.2, 93.2, 92.5 [A1, A2, A3, A4] (Table 1, p. 4).
- C4: With gradual pruning to 87.5%, accuracy collapses part-way through the schedule (top-5 drops to
  the plot's 50% floor) and recovers with continued training; the effect is stronger at higher
  sparsity (InceptionV3) [A1, A4] (Sec. 3, p. 4, Fig. 2b).
- C5: Dense MobileNets at width 1.0, 0.75, 0.5, 0.25 (4.21M, 2.57M, 1.32M, 0.46M parameters) reach
  top-1 70.6, 68.4, 63.7, 50.6 [A3, A4] (Table 2, p. 5).
- C6: Width-1.0 MobileNet pruned 50%, 75%, 90%, 95% (2.13M, 1.09M, 0.46M, 0.25M non-zeros) reaches
  top-1 69.5, 67.7, 61.8, 53.6; so 75% sparse beats the dense 0.5 model by 4.0 points with fewer
  non-zeros, and 90% sparse beats dense 0.25 by 11.2 points at the same count [A1, A2, A3, A4]
  (Table 2, p. 5, Sec. 4.1, pp. 5-6).
- C7: Penn Tree Bank LSTM perplexity (lower is better): large (66M) dense 78.45, then 80%, 85%, 90%,
  95%, 97.5% sparse 77.52, 78.31, 80.24, 87.83, 103.20; medium (19.8M) dense 83.37, then 83.87,
  85.17, 87.86, 96.30, 113.6; small dense (4.6M) 115.30 [A1, A2, A3, A4] (Table 3, p. 6).
- C8: The 90% sparse large LSTM (6.6M non-zeros, perplexity 80.24) beats the dense medium one with 3x
  the parameters (19.8M, 83.37) [A1, A2, A3, A4] (Sec. 4.2, p. 6).
- C9: There is a best compression range: the 85% sparse medium LSTM (3.0M, 85.17) beats the 95% sparse
  large one (3.3M, 87.83), so the authors suggest pruning a 5-10x larger dense model to the target
  size rather than a much larger one by 20x or more, provided the two dense baselines are close; no
  extra tuning was done for high sparsity [A1, A2, A3, A4] (Sec. 4.2, p. 7).
- C10: Translation BLEU (EN-DE / DE-EN): dense 1024-unit (211M) 26.77 / 29.47; 80% sparse (44M) 26.86 /
  29.50; 85% (33M) 26.52 / 29.24; 90% (23M) 26.19 / 28.81; dense 768 (140M) 26.63 / 29.41, 512 (81M)
  26.05 / 28.88, 256 (34M) 23.52 / 26.52 [A1, A2, A3, A4] (Table 4, p. 7).
- C11: Of three ways to apply the schedule to the translation model (all layers together, one layer at
  a time within the pruning interval, global magnitude threshold), the one-layer-at-a-time "layerwise
  constant" variant did best on average; training variance was high [A1, A4] (Sec. 4.3, p. 8).
- C12: Sparse storage overhead for MobileNet: a bit-mask costs 0.52 MB at any sparsity; CSR(C) with
  relative indices costs 1.06, 0.54, 0.23, 0.13 MB at 50%, 75%, 90%, 95%, so it is smaller only at
  high sparsity [A2] (Table 5, p. 8, Sec. 5, p. 9).
- C13: Counting index overhead, large-sparse MobileNets still beat small-dense ones of comparable size
  (MB, top-1): 9.04, 69.5 against 10.28, 68.4; 4.88, 67.7 against 5.28, 63.7; 2.07, 61.8 and 1.13,
  53.6 against 1.84, 50.6 [A1, A2, A3, A4] (Table 6, p. 8).
- C14: The large-sparse advantage over small-dense is larger for the bigger models (the LSTM language
  and translation models) than for MobileNet [A1, A2, A3, A4] (Sec. 5, p. 9).

## Implementation notes

- InceptionV3: all convolution layers follow the same sparsity function (source: Sec. 3, p. 4).
- InceptionV3 timing, read from the plot: pruning runs from about step 20k to about 70k of about
  125k, under an exponentially decaying learning rate (source: Fig. 2a, p. 4).
- MobileNet: only the 1x1 convolutions (74.6% of parameters) and the fully connected layer (24.3%)
  are pruned, not the first convolution or the depthwise layers (1.1%); same schedule as dense
  training with a 10x smaller initial learning rate (source: Sec. 4.1, pp. 5-6).
- PTB: each size keeps its dense model's hyperparameters; embedding, LSTM and softmax weights are all
  pruned (source: Sec. 4.2, p. 6).
- Translation: attention parameters are not pruned. Dense training is 170K iterations at rate 1.0 then
  170K decaying by 0.5 every 17K; pruned training is 70K at 0.5 then the same 170K decay
  (source: Sec. 4.3, p. 8).
- Table 6's sizes equal 4 bytes per non-zero plus the smaller of Table 5's two overheads (source:
  reader's arithmetic on Table 5-6, p. 8).
- t0, n and Δt are not listed per model; the authors released the code as TensorFlow
  `contrib/model_pruning` (not read) (source: Code, p. 9).

## Limitations / open questions

- The paper says efficient inference on these sparse models needs hardware that handles sparse
  matrices (Sec. 1, p. 2); it reports no inference time or energy.
- With 8-bit weights the index overhead would be a larger share of the model; combining pruning with
  quantization is left to future work (Sec. 5, p. 9).
- Internal inconsistency: Sec. 4.1 gives the 90% sparse MobileNet's lead over dense 0.25 as 10.2
  points, but Table 2's 61.8 and 50.6 differ by 11.2 (p. 5, p. 6).
- "Identical memory footprint" (Abstract) holds loosely once indices are counted: the 90% sparse
  MobileNet takes 2.07 MB against 1.84 MB for the dense 0.25 model with the same non-zeros
  (Table 6, p. 8).
- Open question: for a player of a few MB or less, does large-sparse still win after 8-bit
  quantization and index overhead, and at what sparsity does it run faster than the dense net on a
  phone?

## Related

- uses [[han2015connections]]: the magnitude criterion, here applied gradually during training
- uses [[howard2017mobilenets]]: MobileNet and its width multiplier are the main small-dense comparison
- related [[han2016compression]]: cited for combining pruning with quantization
- related [[li2017pruning]]: cited among structured pruning methods the paper sets aside

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
