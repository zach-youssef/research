---
id: jia2023improving
title: Improving Object-centric Learning with Query Optimization
authors: [Baoxiong Jia, Yu Liu, Siyuan Huang]
year: 2023
venue: ICLR 2023 conference paper
url: https://arxiv.org/abs/2210.08990
arxiv: 2210.08990
doi:
pdf_sha256: 2fb43cc4f8aeed9575e3a130b52b83f8cadf4e4bba1dfc4d0586fdbf52085f62
tags: [slot-attention, learned-queries, bi-level-optimization, straight-through, unsupervised-segmentation]
area: object-centric
area2:
status: read
read: 2026-11-29
---

# Improving Object-centric Learning with Query Optimization

## TL;DR

BO-QSA initialises Slot Attention from learned per-slot query vectors (not sampled Gaussian noise)
and trains them with a straight-through estimator: T detached iterations, then one more
iteration whose gradient reaches the queries. Reports state of the art on 3 synthetic and 7 real datasets.

## Problem

Slot Attention samples slots randomly each time, so slots carry no consistent notion of object and
slots with similar initialisations compete for objects on different images (Sec. 1, pp. 1-2). It is
also hard to train: unstable recurrent gradients, needing clipping, warm-up and tuning (Sec. 1,
p. 2). Implicit Slot Attention (I-SA, Chang et al. 2022) stabilises training by detaching the
iterations, but it keeps random init and the paper says it helps only random-init models (Sec. 3.2, p. 4).

## Method

Version read: arXiv v2 (10 Feb 2023, ICLR camera-ready).
- Slot Attention (Eq. 1, Sec. 2.1, p. 2): slots from N(mu, diag(sigma)), T rounds of attention
  (softmax over slots) + GRU/MLP update.
- QSA (Sec. 3.1, p. 3): replace sampling by learnable queries s_0 = phi^init, one vector per slot.
  Queries are not required to encode image features, so they act as probes or anchors (p. 3).
- Bi-level view (Eq. 4-5, Sec. 3.2, pp. 3-4): outer objective is reconstruction, inner is the soft
  clustering solved by fixed-point iteration. I-SA detaches the iterations and takes the
  first-order gradient at the last slots.
- BO-QSA (Alg. 1, Sec. 3.3, p. 4; Fig. 5, p. 17): run T steps of SA, then
  `slots = SG(slots) + init - SG(init)` (value of the detached slots, gradient of identity to the
  queries), then one more SA step. The gradient goes to init, attn and update parameters without
  going through the iterations; the final step is not detached.
- Perturbation (App. A.3.1, p. 17): during training, noise with variance sigma is added to the
  queries, with sigma cosine-annealed from 1 to 0 over N_sigma steps.
- Decoders (App. A.1, p. 16): mixture (per-slot CNN image + mask, softmax over slots) or SLATE-style
  autoregressive transformer over dVAE tokens.

## Assumptions

- A1: Input is single static images with a fixed slot count (K = 2 to 12,
  Table 13) and an image size of 64 or 128 (Table 13, p. 19).
- A2: Encoder is a 4-layer CNN with positional embedding (Table 9, Sec. 5.1, pp. 5-6, p. 18).
- A3: Training is from scratch, unsupervised, with a reconstruction objective, 250k steps, batch 128
  (App. A.3.2-A.3.3, p. 18).
- A4: Slot Attention runs T = 3 iterations in training (Table 12, p. 19). That table is for the
  transformer models; for the mixture models the paper only says the architecture is Locatello et
  al.'s, so T = 3 there is the reader's inference (reader's inference, App. A.3.2, p. 18).
- A5: Foreground-extraction numbers (Table 5) follow Yu et al. 2021: best run reported per dataset,
  and the predicted foreground is the slot whose mask best overlaps the ground-truth foreground
  (Sec. 5.2, p. 7). Table 15's use of this protocol is the reader's inference (reader's
  inference, App. B.1, p. 20).
- A6: The 3D uORF experiments use uORF's own setting (3D scenes, NeRF decoding, uORF's
  hyperparameters, only the slot init and optimisation changed) (App. B.4, p. 22).

## Claims

- C1: With a mixture decoder, BO-QSA reaches ARI-FG 0.93 and MSC-FG 0.89 on ShapeStacks and 0.87 / 0.80
  on ObjectsRoom, above I-SA (0.90 / 0.85; 0.85 / 0.76) and vanilla Slot Attention (0.76 / 0.70;
  0.79 / 0.64), mean of 3 trials; the paper also says it beats Slot Attention by about 15% [A1, A2, A3, A4]
  (Table 1, Sec. 5.1, p. 6).
- C2: On CLEVRTEX, BO-QSA (mixture) gets ARI-FG 80.47 (full), 86.50 (OOD), 63.71 (CAMO); CAMO is
  below DTI's 72.90 (the paper reports only marginal CAMO gains); MSE is higher than some
  baselines (268 vs 146 for MONet on full), which the paper attributes to simple encoder/decoder
  [A1, A2, A3] (Table 2, Sec. 5.1, p. 6).
- C3: The mixture variant gives better segmentation than the transformer variant on synthetic data
  (Table 1). The paper says the transformer variants reconstruct better; its Table 3 supports that
  for ShapeStacks (MSE 72.0 mixture vs 49.3) but not ObjectsRoom (8.1 mixture vs 14.7 transformer).
  Mixture decoders do poorly on real images (Table 5) [A1, A2, A3] (Table 1, Table 3, Table 5,
  Sec. 5.1-5.2, pp. 6-7).
- C4: On real images BO-QSA with a transformer decoder gets foreground-extraction mIoU of 71.0
  (Birds), 82.5 (Dogs), 87.5 (Cars) and 78.4 (Flowers), best-run numbers with the slot chosen
  against the ground-truth foreground; and top multi-object scores on YCB/ScanNet/COCO (mean of 3
  trials, e.g. YCB AP 48.0 vs I-SA 31.5) [A1, A2, A3, A5] (Table 4, Table 5, Sec. 5.2, pp. 6-7).
- C5: Ablation on Dogs (IoU) and ShapeStacks (ARI-FG, MSC-FG), 2x3 over init and optimisation:
  SA* 71.0, 86.7, 84.8; I-SA 80.8, 88.3, 76.8; BO-SA 80.9, 87.7, 66.6; QSA 64.5, 88.1, 76.1;
  I-QSA 59.3, 84.6, 81.8; BO-QSA 82.5, 92.9, 89.2. Both learned queries and the STE are needed:
  neither alone, nor I-SA's detach on queries, matches the combination [A1, A2, A3, A4] (Table 7,
  Sec. 5.3, p. 8).
- C6: Detaching the iterations without a path to the queries (I-QSA) hurts query-init models (Dogs
  IoU 59.3 vs QSA 64.5); the paper's explanation is that a fixed set of start points is a poor
  approximation of the inner fixed point. Training I-QSA with 7 iterations instead of 3 raises IoU to
  80.5 (BO-QSA with 3: 82.5) [A1, A2, A3] (Sec. 3.2, p. 4, Table 7, p. 8, Table 16, App. B.2, p. 20).
- C7: In the test-time iteration study on Dogs, BO-QSA already beats the other variants with a single
  iteration (about 72 mIoU vs about 62 for the next best, read off the plot) [A1, A2, A3] (Fig. 2,
  Sec. 5.3, pp. 8-9).
- C8: In t-SNE of the first-iteration slots on ShapeStacks, BO-QSA's learned initialisations are
  more separable and correspond to post-iteration slots; I-SA has mismatches and I-QSA mixes slots
  like SA; qualitative, one dataset [A1, A2, A3] (Fig. 3, Sec. 5.3, p. 8).
- C9: Query variants that tie the queries to the slot outputs do worse than plain STE on ShapeStacks
  (ARI-FG / MSC-FG): running mean 7.5 / 3.7; K-means centres 21.0 / 4.2; with momentum 51.4 / 15.4
  and 70.6 / 60.4; VQ-style consistency loss (weight 0.01) 88.6 / 85.3; ours 92.9 / 89.2. The paper
  says such constraints learn a dataset mean representation that prevents concept binding
  [A1, A2, A3] (Table 17, Fig. 6, App. B.3, pp. 20-21).
- C10: Learned queries bind to concepts: slots learn consistent contents (colour on ShapeStacks,
  contours on Birds, spatial position on YCB), shown qualitatively with per-slot reconstructions and
  attention maps; the paper says the concept cannot be controlled and is not explicitly bound to
  semantics [A1, A2, A3] (Fig. 4, Sec. 5.4, p. 9, App. C, p. 22).
- C11: Zero-shot transfer: models trained on YCB and applied to ScanNet / COCO get AP 28.24 / 24.21,
  above I-SA (21.62 / 18.39) and SA (1.37 / 1.20); more transfers in Tables 14-15, with exceptions
  (Birds to Cars) [A1, A2, A3, A5] (Table 8, Sec. 5.4, p. 9, Table 14, Table 15, App. B.1, pp. 19-20).
- C12: Adding a small zero-mean random perturbation to the queries during training, with its variance
  annealed (cosine, from 1 to 0 over 30000 steps; no noise on Cars and Flowers), was found
  "empirically helpful for better performance" [A1, A2, A3] (App. A.3.1, p. 17).
- C13: Plugging BO-QSA into uORF (3D) gives "similar or even superior" results at 600 epochs to
  1200-epoch uORF: CLEVR-567 ARI-FG 89.1 vs 85.3, but NV-ARI 74.5 vs 84.4 and ARI 82.9 vs 87.4;
  Room-Chair NV-ARI 76.9 vs 77.9 and ARI 79.8 vs 80.3 (slightly lower), ARI-FG 94.6 vs 91.8
  [A6] (Table 19, App. B.4, p. 22).
- C14: On PTR, ARI-FG is 0.75 vs 0.72 for Slot Attention, MSC-FG 0.61 vs 0.21 [A1, A2, A3]
  (Table 18, App. B.4, p. 21).
- C15: On Birds, BO-QSA (transformer) reaches mIoU 71.0 without large-scale pretraining or data
  augmentation, "comparable" to ImageNet-pretrained contrastive methods (R2O 71.2, MoCo v2 63.5,
  BYOL 56.1, K-means on features) [A1, A2, A3, A5] (Table 6, p. 7, Sec. 5.2, pp. 7-8).

## Implementation notes

- Mixture setting: 250k steps, batch 128, lr 4e-4, warm-up 5k, decay 50k, slot dim 64, MLP hidden
  128 (source: Table 11, App. A.3.2, p. 18).
- Transformer setting: lr 1e-4, warm-up 10k, slot dim 256, 4-layer 4-head decoder, dVAE vocab 1024,
  3 SA iterations (source: Table 12, p. 19). Their dVAE kernel is 3, not 1 and the CNN replaces
  the dVAE encoder as SA input (source: App. A.3.3, p. 18).
- Slot counts per dataset 2 to 12 (source: Table 13, p. 19).
- Query noise sigma starts at 1, cosine anneal to 0 over 30000 steps (0 steps on Cars, Flowers)
  (source: App. A.3.1, p. 17).
- Initialisation of phi^init: not stated; a guess is Xavier-uniform or standard-normal parameters
  (source: assumption; authors' code at bo-qsa.github.io not read).
- Gradient clipping: not stated for BO-QSA; guess none, with warm-up and decay as in Table 11
  (source: assumption).
- The noise distribution is described only as zero-mean with variance sigma; Gaussian is a guess
  (source: assumption, App. A.3.1, p. 17).
- Results in Tables 1, 2 and 4 are means over 3 trials (source: Table 1, p. 6).
- SLATE on ShapeStacks used image size 96, as 128 put all objects in one slot (source: App. A.3.4,
  pp. 18-19).

## Limitations / open questions

- Fixed number of slot queries; cannot adapt to new concepts or more objects (Sec. 6, p. 9; App.
  C, p. 22).
- Concept binding must be mined by humans; more powerful encoders/decoders do not guarantee better
  results (App. C, p. 22).
- Open question: no ablation of the query noise, and no measure of how different the K queries are
  during or after training; collapse or near-identical slots is not reported on.
- Open question: all data are static scenes with at most 12 slots; the shmup setting (K large,
  many small sprites, video) is far outside it.
- Open question: results on 3 trials with variances only; some gains are small relative to them
  (e.g. Table 2).

## Related

- extends [[locatello2020slot]]: replaces the sampled init with learned queries and changes the training gradient.
- related [[kipf2022conditional]]: that paper's conditional init is another route to consistent slot identity (cited here as the motivation, Sec. 1).
- related [[seitzer2023bridging]]: DINOSAUR trains Slot Attention on frozen DINO features, a different route to real-image segmentation.
- related [[fan2024adaptive]]: addresses the fixed slot number the paper lists as a limit.
- Chang et al. 2022, chang2022object (I-SA), the method BO-QSA most directly extends; not on main yet.
- related [[delfosse2023continuity]]: object-centric training for RL with motion and continuity.

## Experiments

<!-- kb:begin experiments -->
- [2026-11-30-object-encoder-x4c](../../experiments/2026-11-30-object-encoder-x4c/results.md): C12 inconclusive
- [2026-12-01-object-encoder-x4c-stage2](../../experiments/2026-12-01-object-encoder-x4c-stage2/plan.md) (approved): tests C12
<!-- kb:end experiments -->
