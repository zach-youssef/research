---
id: zagoruyko2017paying
title: "Paying More Attention to Attention: Improving the Performance of Convolutional Neural Networks via Attention Transfer"
authors: [Sergey Zagoruyko, Nikos Komodakis]
year: 2017
venue: ICLR 2017 (arXiv v3 read)
url: https://arxiv.org/abs/1612.03928
arxiv: 1612.03928
doi:
pdf_sha256: e4f13e6dda75d070d4524e2e8fac3074b3b7af3744ed5d66dbbe39170b067be8
tags: [distillation, model-compression, attention-transfer, intermediate-features, convolutional-network, image-classification]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Paying More Attention to Attention: Improving the Performance of Convolutional Neural Networks via Attention Transfer

<!-- arXiv v3 PDF; licence: arXiv.org perpetual non-exclusive licence 1.0. Notes paraphrase. -->

## TL;DR

A student CNN also matches the teacher's normalised spatial attention maps (channel-pooled
activations). Cuts error on CIFAR-10 (e.g. 8.77 to 7.93% for WRN-16-1), fine-grained and scene
fine-tuning, and ImageNet (ResNet-18 top-1 30.4 to 29.3%); no inference speed is measured.

## Problem

Can a teacher improve a smaller CNN student by telling it where it looks? FitNets trained thin,
deeper students with regression to hidden features; the authors want shallower students and no
added weights (Sec. 1, pp. 1–2, Sec. 2, p. 3).

## Method

- **Activation attention map:** collapse a layer's C×H×W activations to H×W by `Σ|A_i|`,
  `Σ|A_i|^p` or `max|A_i|^p` over channels (Eq. 1, Sec. 3.1, p. 3).
- **Loss:** cross-entropy plus `β/2 · Σ_j ‖Q_S^j/‖Q_S^j‖₂ − Q_T^j/‖Q_T^j‖₂‖_p` over chosen layer
  pairs, p = 2, Q the vectorised map; the L2 normalisation matters (Eq. 2, p. 5, p. 6).
- **Where:** with equal depth, possibly after every residual block; otherwise at the output of each
  group of blocks. Maps of different resolution can be interpolated (Sec. 3.1, pp. 4–5, Fig. 5).
- **With KD:** add Hinton's softened-label cross-entropy term (p. 6).
- **Gradient attention:** match the gradient of the loss with respect to the input between student
  and teacher, which needs a second backpropagation (Eq. 3–5, Sec. 3.2, p. 6). A related
  regulariser penalises the difference from the flipped image's gradient (Eq. 6, p. 6).

## Assumptions

- A1: Teacher and student are convolutional networks with spatial feature maps, compared at the
  same spatial resolution (interpolated if needed) (Sec. 3.1, p. 5).
- A2: The absolute value of a hidden activation indicates that neuron's importance for the input
  (Sec. 3.1, p. 3).
- A3: The task is supervised image classification: the student also trains on ground-truth labels
  (Eq. 2, p. 5, Sec. 4, p. 6).
- A4: A trained, fixed teacher sees the same input as the student (reader's inference, Eq. 2, p. 5).
- A5: In the gradient-based transfer comparison, the students and the gradient-based runs use no batch
  normalisation (Sec. 4.1.3, p. 8).

## Claims

- C1: On CIFAR-10 (test error %, median of 5 seeds) activation AT beats the student alone in all
  four pairs. Student / AT / full-activation / KD / AT+KD / teacher: NIN-thin 0.2M from NIN-wide 1M
  9.38/8.93/9.05/8.55/8.33/7.28; WRN-16-1 0.2M from WRN-16-2 0.7M 8.77/7.93/8.51/7.41/7.51/6.31;
  WRN-16-1 from WRN-40-1 0.6M 8.77/8.25/8.62/8.39/8.01/6.58; WRN-16-2 0.7M from WRN-40-2 2.2M
  6.31/5.85/6.24/6.08/5.71/5.23 [A1, A2, A3, A4] (Table 1, p. 7).
- C2: Neither of AT and KD always wins: KD is better in the first two pairs of C1, AT in the last
  two; AT+KD beats both in three pairs but not WRN-16-1 from WRN-16-2 (7.51 vs KD 7.41)
  [A1, A2, A3, A4] (Table 1, p. 7).
- C3: Transferring attention maps gives more than FitNets-style L2 transfer of the full
  activations (with 1×1 convolutions to match shapes), whose gain over the baseline was minimal;
  both speed up convergence [A1, A2, A3, A4] (Sec. 4.1.2, pp. 7–8, Table 1, p. 7, Fig. 7b, p. 12).
- C4: WRN-16-1 from WRN-16-2, one transfer loss in group 1, 2 or 3 alone gives 8.11, 7.96, 7.97%
  error; all three give 7.93 (no transfer 8.77) [A1, A2, A3, A4] (Sec. 4.1.1, p. 7).
- C5: Same pair, by mapping function: sum 7.99, sum of squares 7.93, sum of fourth powers 8.09,
  max 8.08, none 8.77 [A1, A2, A3, A4] (Table 2, p. 8).
- C6: On a thin NIN without batch norm (CIFAR-10, single run, flips only, no weight decay), error %:
  baseline 13.5, gradient-norm penalty 12.5, gradient AT 12.1, KD 12.1, flip-symmetry penalty
  11.8, activation AT 11.2. The 11.2 isn't like for like: it used a newly trained teacher with
  batch norm and no ReLU before pooling, with losses on convolution outputs [A2, A3, A4, A5] (Table 3, p. 8, Sec. 4.1.3, p. 8).
- C7: Fine-tuning ImageNet-pretrained ResNet-18 with a fine-tuned ResNet-34 teacher (AT on the last
  two groups), error % on CUB / MIT Scenes: student 28.5/28.2, KD 27/28.1, AT 27/27.1, teacher
  26.5/26 [A1, A2, A3, A4] (Table 4, p. 9, Sec. 4.2.1, p. 9).
- C8: ImageNet, ResNet-18 from ResNet-34, AT on the last two groups, single-crop validation error
  top-1/top-5: ResNet-18 30.4/10.8, with AT 29.3/10.0, ResNet-34 26.1/8.3
  [A1, A2, A3, A4] (Sec. 4.2.2, p. 9, Table 5, p. 13).
- C9: KD did not help ImageNet ResNet-18 from ResNet-34: with the CIFAR settings it hurt
  convergence; with student and teacher of the same architecture it converged much more slowly
  (not run to the end) [A3, A4] (Sec. 4.2.2, p. 9).
- C10: Activation-map statistics correlate with the predicted object, more so in more accurate
  networks, and early, middle and top layers focus on edges-like points, discriminative parts and
  whole objects. This is a visual observation [A1, A2] (Sec. 3.1, p. 4, Fig. 2, Fig. 4, p. 5).
- C11: Combined with KD, activation AT adds very little training cost, since the teacher's maps
  come from the forward pass KD already needs [A1, A4] (p. 6).

## Implementation notes

- β is set to 10³ divided by (number of elements in the attention map × batch size), per layer,
  so it comes to about 0.1; it is decayed during training when combined with KD
  (source: Sec. 4.1.1, p. 7).
- Full-activation transfer also L2-normalises and decays β; between equal-width networks of
  different depth it regresses activations directly (source: Sec. 4.1.2, p. 7).
- KD on CIFAR: temperature 4 (stated for ResNet transfers), α = 0.9 (source: Sec. 4.1, p. 7).
- Attention function used from there on: sum of squares (source: Sec. 4.1.1, p. 7).
- CIFAR: horizontal flips, random crops, mean/std normalisation (no ZCA), batch norm
  (source: Sec. 4.1, p. 7).
- CUB and Scenes: batch norm fixed and the first residual group frozen; CUB uses bounding-box
  crops rescaled to 256 then random crops; about 5K training images each (source: Sec. 4.2.1, p. 9).
- ImageNet: fb.resnet.torch, 2 Titan X cards, hyperparameters kept from the fine-tuning runs
  (source: Sec. 4.2.2, p. 9, App. A.2, p. 13).
- Code: https://github.com/szagoruyko/attention-transfer, not read (source: Abstract, p. 1).

## Limitations / open questions

- CIFAR's 32×32 images leave little spatial resolution for attention (Sec. 4.1, p. 7).
- Gradient-based transfer was tried only on NIN without batch norm (Sec. 4, p. 7, Sec. 4.1.3, p. 8).
- Detection and localisation, where spatial information matters more, are future work (Sec. 5, p. 9).
- Inconsistency: the text says AT matches KD on Scenes and is much better on CUB (Sec. 4.2.1,
  p. 9); Table 4 shows the reverse (CUB: both 27; Scenes: AT 27.1, KD 28.1). C7 follows the table.
- Inconsistency: Table 5's caption says transfer losses are added at epoch 60 of 100, but in
  Fig. 7a the AT run's curves already separate from the baseline's in the first epochs
  (Table 5, p. 13, Fig. 7a, p. 12; reader's observation from the plot).
- Inconsistency: sum-based maps are said to beat max-based ones, yet fourth-power sum (8.09) is
  no better than max (8.08) (Sec. 4.1.1, p. 7, Table 2, p. 8).
- Open question (reader's): all students are classifiers with labels. Nothing tests policies,
  distillation without ground-truth labels, or whether a student keeps source-task ability.
- Open question (reader's): students are small in parameters (0.2M to 11M-class ResNet-18), but no
  latency, FLOPs or device measurement is given.

## Related

- related [[romero2015fitnets]]: the full-feature hint approach it argues against and compares with (Sec. 2, p. 3, Sec. 4.1.2, p. 7).
- uses [[hinton2014distilling]]: its KD is compared and
  combined with AT (p. 6, Table 1, p. 7).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
