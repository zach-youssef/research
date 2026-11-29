---
id: khosla2020supervised
title: Supervised Contrastive Learning
authors: [Prannay Khosla, Piotr Teterwak, Chen Wang, Aaron Sarna, Yonglong Tian, Phillip Isola, Aaron Maschinot, Ce Liu, Dilip Krishnan]
year: 2020
venue: NeurIPS 2020
url: https://arxiv.org/abs/2004.11362
arxiv: 2004.11362
doi:
pdf_sha256: b6f1f9ed63e6fcc3d387fa069425848d4791e35db1ea5b404441e0fdcab885a6
tags: [contrastive-learning, supervised, representation-learning, metric-learning, loss, classification]
area: representation-learning
area2:
status: read
read: 2026-11-28
---

# Supervised Contrastive Learning

## TL;DR

Batch contrastive loss with labels: all same-class samples (and the other view) are positives, the
rest of the batch negatives, temperature 0.1. With a linear probe it reaches 78.7% (ResNet-50) and
81.4% (ResNet-200) ImageNet top-1, above cross-entropy; more positives and larger batches help.

## Problem

Cross-entropy is sensitive to noisy labels and can yield poor margins, and the alternatives
had not beaten it on large-scale data such as ImageNet. Self-supervised contrastive losses use one
positive per anchor (an augmented copy) and cannot use labels (Sec. 1, pp. 1-2).

## Method

- Pipeline: two random augmentations per sample (a "multiviewed batch" of 2N); encoder Enc gives a
  2048-d vector r, L2-normalised; a projection network (MLP with one 2048-d hidden layer and
  128-d output, or a linear layer) gives z, again normalised; the projection head is discarded
  after pretraining; a linear classifier is trained on the frozen r with cross-entropy
  (Sec. 3, Sec. 3.1, p. 4).
- Self-supervised loss, Eq. 1 (p. 4): one positive j(i) per anchor, 2N-2 negatives.
- Two supervised generalisations, Eq. 2-3 (p. 5): P(i) is the set of other batch indices with the
  anchor's label; L_out averages the log-ratios over positives (sum outside the log), L_in puts
  the average inside the log. The paper adopts L_out.
- Gradient wrt z_i has the same form for both (Eq. 4-6, p. 6; derivation in Sec. 6,
  pp. 14-15); the difference is the weight on positives (X_ip = 1/|P(i)| for L_out, a softmax over
  positives for L_in), which equal each other if all positives share one embedding (Eq. 6).
- Hard positive/negative mining is implicit with normalised embeddings: easy pairs (cosine near 1
  for positives, near -1 for negatives) contribute near-zero gradient (Sec. 7,
  pp. 16-17).
- Special cases (Sec. 8-9, pp. 17-19): triplet loss with margin 2 tau for one positive
  and one negative; N-pairs when each anchor has one positive from another image and tau = 1;
  self-supervised when P(i) is the other view only.
- Training: 700 epochs for ResNet-200, 350 for smaller models; tau = 0.1 everywhere; loss scaled by
  tau for stability; batch 6144 (ResNet-50), 4096 (ResNet-200); LARS for pretraining and RMSProp
  for the linear head on ImageNet, SGD with momentum on CIFAR (Sec. 4.5, p. 9; Sec. 14.1,
  p. 21).

## Assumptions

- A1: Class labels are available for every training sample, and the positives of an anchor are
  all batch samples sharing its label (Sec. 3.2.2, p. 5).
- A2: Batches are large relative to the number of classes (6144 for ResNet-50 on 1000 classes), so
  many positives and negatives per anchor are present (Sec. 3.2.2, Sec. 4.5, p. 5, p. 9).
- A3: Embeddings fed to the loss are L2-normalised and the temperature is small (0.1) (Sec. 3.1,
  Sec. 4.5, p. 4, p. 9).
- A4: Strong image augmentation (AutoAugment for ResNet-50, Stacked RandAugment for ResNet-200)
  generates the views (Sec. 4, p. 6, Sec. 14.2, p. 21).
- A5: Natural-image classification benchmarks (ImageNet, CIFAR-10/100, 12 transfer sets) with
  ResNet encoders; results are not shown for non-image data (Sec. 4, p. 6).

## Claims

- C1: The supervised loss with the positives' average outside the log (L_out) reaches 78.7% top-1
  on ImageNet ResNet-50 (batch 6144), far above L_in's 67.4%; the authors attribute the gap to
  L_in's gradient being more exposed to bias in the positives [A1, A2, A3, A4] (Table 1, p. 5,
  Sec. 3.2.2, pp. 5-6).
- C2: SupCon beats cross-entropy on ImageNet: ResNet-50 78.7 vs 77.6 (their cross-entropy
  re-implementation; 78.2 in Table 2, 77.4 for MixUp, 78.6 for CutMix), ResNet-200 81.4 vs 80.9,
  and ResNet-101 reaches 80.2 [A1, A2, A3, A4, A5] (Table 3, p. 7, Table 2, p. 7).
- C3: On ResNet-50, SupCon is 96.0 / 76.5 / 78.7 on CIFAR-10 / CIFAR-100 / ImageNet against
  cross-entropy 95.0 / 75.3 / 78.2, SimCLR 93.6 / 70.7 / 70.2 and max-margin 92.4 / 70.5 / 78.0
  [A1, A2, A3, A4, A5] (Table 2, p. 7).
- C4: Cross-entropy baselines did not close the gap with larger effective batches (batch 12288:
  77.5%) or 1400 epochs (77.0%) [A5] (Sec. 4.1, p. 7).
- C5: The N-pairs loss in the same framework (batch 6144) gets only 57.4%; the authors list
  multiple views, lower temperature and many more positives as missing factors [A1, A2, A3, A5]
  (Sec. 4.1, p. 7, Sec. 9, p. 19).
- C6: The number of positives matters: with at most k positives per anchor (ResNet-50, batch 6144,
  350 epochs) top-1 is 69.3 (1, the self-supervised case), 76.6 (3), 78.0 (5), 78.4 (7), 78.3
  (9), 78.5 (no cap, 13 in expectation) [A1, A2, A3, A4] (Sec. 11, Table 5, p. 19).
- C7: Temperature 0.1 was best on ResNet-50; lower temperature helps hard-pair mining but
  extremely low values are numerically unstable, and the optimum can be worth nearly 3% [A1, A3] (Sec. 4.5,
  p. 9, Fig. 4d, p. 8, Sec. 10, p. 19).
- C8: Batch size helps both losses but SupCon is higher at every size, including small ones;
  batch 2048 suffices for most purposes; with a memory bank of 8192 128-d vectors and batch 256
  SupCon reaches 79.1% (ResNet-50, 8 V100, SGD) [A1, A2, A4, A5] (Fig. 4b, p. 8, Sec. 4.5, p. 9,
  Sec. 4.1, p. 7).
- C9: Training length: accuracy plateaus around 200 epochs for ResNet-50, and the linear stage needs
  about 10 epochs (or can be trained jointly with gradient blocked from the encoder, at roughly the
  same accuracy) [A1, A2, A3, A4, A5]
  (Fig. 4c, p. 8, Sec. 4.5, p. 9).
- C10: SupCon is more stable than cross-entropy to changes of augmentation, optimizer and
  learning rate (lower variance across them), and outperforms it at every RandAugment magnitude
  tried [A1, A2, A3, A4, A5] (Fig. 4a, p. 8, Fig. 7, p. 22, Sec. 4.3, p. 8).
- C11: Robustness: on ImageNet-C, SupCon ResNet-50 / ResNet-200 have mCE 67.2 / 50.6 against
  cross-entropy (their implementation) 68.6 / 52.4 on ResNet-50 / ResNet-200, and relative mCE
  94.6 / 66.5 against 96.2 / 69.1; accuracy degrades more slowly with severity, but
  calibration error rises with severity unlike cross-entropy ResNet-200 (Table 6; the caption of
  Fig. 6 says the opposite, that SupCon does not suffer rising calibration error, so this
  follows the table) [A1, A2, A3, A4, A5] (Fig. 3, p. 8, Table 6, Fig. 6, p. 20).
- C12: Transfer: over 12 datasets SupCon is on par with cross-entropy and SimCLR (means 84.27 vs
  84.67 vs 84.81 on ResNet-50; 85.67 vs 85.77 on ResNet-200); the authors say architecture
  dominates [A1, A2, A3, A4, A5] (Table 4, p. 8).
- C13: Cross-entropy representations used in two stages (train, reinitialise the last layer,
  retrain it) lose accuracy (77.1 to 73.7) against SupCon's 78.7 [A5] (Table 7, p. 21).
- C14: The best augmentation differs by encoder: AutoAugment for ResNet-50 and Stacked RandAugment
  for ResNet-200; for ResNet-50 the same augmentation in both stages is best except Stacked
  RandAugment [A4, A5] (Sec. 14.2, Table 9, pp. 21-22).
- C15: Optimizers: LARS pretraining with RMSProp linear head is the best combination on ImageNet
  (78.7 vs 77.7 for momentum/momentum on ResNet-50, Table 8 with 350 pretraining plus 350 linear
  epochs) [A5] (Table 8, p. 21).

## Implementation notes

- Embedding dims: representation 2048, projection output 128, hidden 2048 (source: Sec. 3.1, p. 4).
- Loss is the sum over the 2N anchors (Eq. 2); its normalisation (mean vs sum over anchors) and
  the exact "rescale by tau" in training are not specified (source: assumption: mean over
  anchors).
- Learning rates, weight decay and warmup are not given in the paper (source: the authors'
  TensorFlow code https://t.ly/supcon and a PyTorch implementation, github.com/HobbitLong/SupContrast,
  both linked on p. 1, neither read).
- A sample's own other view is a positive, and views of the anchor itself are excluded from
  negatives (source: Sec. 3.2.2, p. 5, P(i) and A(i) = I minus i).
- To restrict positives (e.g. exclude cross-game pairs) define P(i) as the allowed set and keep
  the rest of the batch as negatives; the paper's cap experiment removes uncounted positives from
  the denominator too (source: Sec. 11, p. 19).
- Batch must be large enough for several same-class members: the paper's batch 6144 over 1000
  classes has about 6 positives per anchor before the augmentation doubling (source: Sec. 11,
  p. 19).

## Limitations / open questions

- The authors admit the hard-mining benefit comes at the cost of large batch sizes (Sec. 8,
  p. 18).
- Link between the objective and transfer performance is left to future work (Sec. 4.4, p. 8).
- No tests with few images per class, with label noise, with class imbalance, or outside natural
  images (reader's inference): the claims rest on ImageNet-scale, 1000-class data.
- Reader's questions: identity classes whose number reaches the hundreds or thousands within one
  batch (positives per anchor falls to the augmentation partner only) behave like the
  self-supervised row of Table 5 (69.3 vs 78.5); an identity loss over small batches would need
  a memory bank or class-balanced sampling, of which the paper tests only the bank.

## Related

- related [[srinivas2020curl]]: contrastive pretraining of an encoder for RL, with instance (not class) positives, the self-supervised special case of SupCon.
- related [[liu2025prototypes]]: another representation-learning method whose frozen encoder is evaluated across domains.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
