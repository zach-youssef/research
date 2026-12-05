---
id: evci2020rigging
title: "Rigging the Lottery: Making All Tickets Winners"
authors: [Utku Evci, Trevor Gale, Jacob Menick, Pablo Samuel Castro, Erich Elsen]
year: 2020
venue: ICML 2020 (arXiv v3 read)
url: https://arxiv.org/abs/1911.11134
arxiv: 1911.11134
doi:
pdf_sha256: 0c50a2ecaffc8dba1412382966111108dad6e7325b1b41c4c456482be09969a6
tags: [model-compression, pruning, unstructured-pruning, sparse-training, sparsity, lottery-ticket, mobilenet, recurrent-network]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Rigging the Lottery: Making All Tickets Winners

## TL;DR

RigL trains a network sparse from a random start, periodically dropping the smallest weights and
growing those with the largest gradients. With training extended 5x it matches or beats gradual
pruning on ImageNet CNNs, usually for fewer counted FLOPs; not so on a character language model.

## Problem

Dense-to-sparse methods need at least the memory and compute of dense training, which caps the sparse
model at the largest dense one that can be trained, and sparse networks with a fixed mask train poorly
(Sec. 1, pp. 1-2).

## Method

- Start from a random sparse mask. Every ΔT steps until T_end, per layer: drop the fraction
  f(t) = α/2 (1 + cos(tπ/T_end)) of active weights with smallest magnitude, and grow as many inactive
  ones with the largest gradient magnitude, initialised to zero. Other steps are ordinary sparse
  gradient steps (Sec. 3, pp. 3-4, Alg. 1).
- Dense gradients are needed only at update steps, so their amortised cost stays proportional to
  density when ΔT > 1/(1 − s) (Sec. 3, p. 4).
- Layer sparsities are fixed: Uniform (first layer dense), Erdős-Rényi, or Erdős-Rényi-Kernel (ERK,
  which makes large layers sparser using channel and kernel sizes); biases and batch norm stay dense
  (Sec. 3, p. 3).
- Subscript Mx (RigL 5x) means M times the training steps, with learning rate anchors and T_end scaled
  too (Sec. 4, p. 4).
- Baselines: Static (fixed random mask), SNIP, SET (random growth), SNFS (momentum growth), DSR and DNW
  (reported), Small-Dense, and gradual pruning ([[zhu2018prune]]; ImageNet numbers from
  [[gale2019sparsity]]) (Sec. 4, p. 4, Fig. 2, p. 5).
- FLOPs are counted analytically from layer sparsities (backward = 2x forward), not measured
  (App. H, pp. 14-15).

## Assumptions

- A1: sparsity is unstructured, with a fixed weight budget per layer (Sec. 3, p. 3)
- A2: compute cost is a FLOP count that assumes zeros are skipped in training and inference
  (App. H, pp. 14-15, Fig. 2, p. 5)
- A3: the tasks are supervised image classification (ImageNet, CIFAR-10, MNIST) and next-character
  prediction (WikiText-103) (Sec. 4, p. 4, App. B, p. 12)
- A4: training can be run longer than the dense schedule; the claim's multiplier is how much longer
  (Sec. 4, p. 4)

## Claims

- C1: 80% sparse ResNet-50, uniform, 1x steps, top-1 (dense 76.8): Static 70.6, SNIP 72.0, Small-Dense
  72.1, SET 72.9, RigL 74.6; RigL costs 0.23x dense training and test FLOPs [A1, A2, A3] (Fig. 2, p. 5).
- C2: 90% sparse, same setting: Static 65.8, SNIP 67.2, Small-Dense 68.9, SET 69.6, RigL 72.0, at
  0.10x FLOPs [A1, A2, A3] (Fig. 2, p. 5).
- C3: RigL 5x uniform reaches 76.6 (80%) and 75.7 (90%) at 1.14x and 0.52x dense training FLOPs and
  0.23x and 0.10x test FLOPs; Small-Dense 5x reaches 73.9 and 71.3 [A1, A2, A3, A4] (Fig. 2, p. 5).
- C4: RigL 5x with ERK reaches 77.1 (80%) and 76.4 (90%), at 2.09x and 1.23x training FLOPs and 0.42x
  and 0.24x test FLOPs [A1, A2, A3, A4] (Fig. 2, p. 5).
- C5: Gradual pruning (from Gale et al.) gives 75.6 and 73.9 at 1x, 76.5 and 75.2 at 1.5x steps (80%,
  90%), with training FLOPs 0.56x, 0.51x, 0.84x, 0.76x [A1, A2, A3, A4] (Fig. 2, p. 5).
- C6: At 96.5% sparsity RigL 5x ERK reaches 72.7 against 69.26 for pruning at 1.5x steps
  [A1, A2, A3, A4] (Sec. 4.1.1, p. 6, Table 4, p. 17).
- C7: Every sparse method improves with longer training; Static stays below Small-Dense, which stays
  below the dynamic methods, and SET saturates near 75% (80% sparse ResNet-50)
  [A1, A2, A3, A4] (Sec. 4.1.1, p. 5, Fig. 2).
- C8: MobileNet-v1 on ImageNet (dense 72.1), 75% and 90% sparse: RigL 5x 71.5 and 67.0 (ERK 71.9 and
  68.1; FLOPs 0.27x, 0.12x, ERK 0.52x, 0.27x), Small-Dense 5x 66.0 and 57.7, published pruning
  67.7 and 61.8 [A1, A2, A3, A4] (Fig. 3, p. 6).
- C9: A width-1.98 MobileNet-v1 at 75% sparsity, with the dense width-1 model's FLOPs and parameter
  count, trained 5x with RigL reaches 76.4, 4.3 points above dense (ERK 77.0 at 1.91x FLOPs)
  [A1, A2, A3, A4] (Sec. 4.1.2, p. 6, Fig. 3).
- C10: On a 75% sparse character-level GRU (WikiText-103) RigL beats the other sparse training methods
  but does not match magnitude pruning in validation bits per step [A1, A3] (Sec. 4.2, p. 7,
  Fig. 4, App. I, pp. 15-16).
- C11: WideResNet-22-2 on CIFAR-10 (dense 94.1): RigL matches pruning with a fraction of the training
  resources; some 50% sparse nets beat dense; longer training barely helps Static. At 1x steps RigL
  is about half a point behind pruning, closed by training longer [A1, A2, A3, A4]
  (Sec. 4.3, p. 7, App. J, p. 16).
- C12: ERK beats uniform and Erdős-Rényi, by more at higher sparsity, but needs about twice the FLOPs
  of uniform (ResNet-50); it is also best for SET, SNFS and Static [A1, A2, A3]
  (Sec. 4.4, pp. 7-8, Fig. 5, App. C, p. 13).
- C13: Updating every 100 steps with initial drop fraction 0.3 or 0.5 is best; even every 1000 steps
  RigL stays above 73.5% top-1 [A1, A3] (Sec. 4.4, p. 8, Fig. 5).
- C14: No low-loss path (linear, quadratic or cubic Bézier) was found in the sparse space between a
  Static and a pruned solution, while a curve through the dense space is nearly monotonic; RigL
  started from the Static solution reaches 76.0 against 73.0 for further Static training
  [A1, A3] (Sec. 4.4, pp. 8-9, Fig. 6, p. 8).
- C15: No special lottery tickets: from RigL's final mask and the original initial weights, fixed-mask
  training gets 70.82 and RigL 73.93, against 74.55 for RigL from random and 76.06 for RigL 2x
  [A1, A3] (App. E, pp. 13-14, Table 3, p. 15).
- C16: LeNet-300-100 on MNIST: RigL finds smaller, cheaper networks (31914 bytes, 12.6 KFLOPs, 1.44%
  error; RigL+ 16113 bytes, 6.2 KFLOPs, 1.57%) than SBP, L0 and VIB structured pruning (best 38696
  bytes, 19.1 KFLOPs, 1.6%) at a lower training cost; RigL errors are the best seen during training,
  final 1.48 and 1.69 [A1, A2, A3] (App. B, pp. 12-13, Table 2).

## Implementation notes

- ImageNet: SGD momentum 0.9, L2 0.0001, label smoothing 0.1, batch 4096, 32000 steps (about 100
  epochs), warm-up to 1.6 at epoch 5, x0.1 at epochs 30, 70, 90; ΔT = 100, α = 0.3, T_end = 25k
  (source: Sec. 4, p. 4).
- CIFAR-10: 250 epochs, batch 128, rate 0.1 divided by 5 every 30k steps, L2 5e-4, ΔT = 100, ERK,
  T_end = 75k (source: Sec. 4, p. 4, Sec. 4.3, p. 7).
- Language model: Adam 7e-4, 200k steps, α = 0.1, mask updates to the end; pruning baseline from step
  50k to 150k every 1k (source: App. I, pp. 15-16).
- MobileNets keep the first layer and depthwise convolutions dense; sparsities quoted are over the
  pruned layers (true values 74.2, 84.1, 89, 94% for 75, 85, 90, 95%) (source: Sec. 4.1.2, p. 6).
- With data parallelism, replicas must grow and drop the same connections and the gradients of masked
  weights must be all-reduced explicitly; the authors' bugs here cost accuracy
  (source: App. M, p. 17).
- Table 3's sparsity is not stated; its random-init RigL accuracy and 0.23x training FLOPs match the 80%
  ResNet-50 uniform RigL ones, so it is taken to be 80% (source: assumption).
- Code: https://github.com/google-research/rigl, not read (source: Sec. 4, p. 4).

## Limitations / open questions

- Training truly large sparse models is unexplored for lack of hardware and software support
  (Sec. 5, p. 9); the training-cost savings are FLOP counts, with no wall-clock, phone or CPU timing.
- Pruning comparisons on ImageNet use other papers' numbers, with different training lengths from
  RigL 5x (Fig. 2, p. 5, Fig. 3, p. 6).
- Internal inconsistency: the text says RigL, trained 5x, needs fewer training FLOPs than pruning
  except for 80% RigL-ERK (Sec. 4.1.1, p. 5), but Fig. 2's table also has 80% uniform RigL 5x (1.14x)
  and 90% RigL 5x ERK (1.23x) above pruning 1.5x (0.84x, 0.76x).
- Table 4 looks partly mis-copied: its whole 95% training-FLOPs column equals Fig. 2's 80% column,
  the 96.5% training-FLOPs cells from Static (ERK) down equal the 90% values, and Static (ERK)'s test
  FLOPs (0.42x, 0.24x) and accuracies (72.1, 67.7) are its 80% and 90% entries, while the other ERK
  rows read 0.12x and 0.11x at test (p. 5, Table 4, p. 17). Do not rely on those cells.
- An appendix reports that the authors' early implementations had bugs, since fixed (App. M, p. 17).
- Open question: how much of RigL's counted saving survives on real hardware, given that sparse
  kernels run below dense FLOP rates ([[elsen2020sparse#C8]])?

## Related

- uses [[zhu2018prune]]: its gradual pruning is the main dense-to-sparse baseline and tooling
- uses [[gale2019sparsity]]: takes its pruning results as the bar and trains sparse instead
- related [[frankle2019lottery]]: with RigL's mask the original initialisation gives no gain (App. E)
- related [[han2015connections]]: magnitude as the criterion for removing connections
- related [[han2016compression]]: cited for iterative pruning needing many retraining rounds
- uses [[howard2017mobilenets]]: MobileNet-v1 experiments
- uses [[sandler2018mobilenetv2]]: MobileNet-v2 experiments
- related [[liu2019rethinking]]: assumed in the MNIST comparison, that pruned structures can be
  trained from scratch
- related [[elsen2020sparse]]: cited for sparse CNN inference speed-ups

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
