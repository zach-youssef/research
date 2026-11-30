---
id: seitzer2023bridging
title: Bridging the Gap to Real-World Object-Centric Learning
authors: [Maximilian Seitzer, Max Horn, Andrii Zadaianchuk, Dominik Zietlow, Tianjun Xiao, Carl-Johann Simon-Gabriel, Tong He, Zheng Zhang, Bernhard Schölkopf, Thomas Brox, Francesco Locatello]
year: 2023
venue: ICLR 2023
url: https://arxiv.org/abs/2209.14860
arxiv: 2209.14860
doi:
pdf_sha256: cf4ce030bf8227a94fde14271869bf62426415bbba2249acefb60e21363f735e
tags: [object-centric, slot-attention, self-supervised, dino, feature-reconstruction, object-discovery, frozen-encoder]
area: object-centric
area2:
status: read
read: 2026-11-28
---

# Bridging the Gap to Real-World Object-Centric Learning

## TL;DR

DINOSAUR trains Slot Attention to reconstruct patch features of a frozen self-supervised ViT, not
pixels. It is the first image-only unsupervised slot model that works on COCO and PASCAL VOC
(COCO FG-ARI 34.1), and it lifts MOVi-C/E FG-ARI from about 44 to 65-69.

## Problem

Slot Attention and SLATE reconstruct pixels, which lets low-level colour statistics define
the groups; they work on simple synthetic data but fail on real images and even on MOVi (Sec. 1,
pp. 1-2). Earlier fixes need motion, depth or box hints (Sec. 1, pp. 1-2). The paper asks whether a
better reconstruction target alone gives object grouping.

## Method

- Frozen ViT (DINO) gives patch features h (N x D_feat); an encoder gives features for Slot
  Attention, which produces K slots; a decoder reconstructs h from the slots; loss is
  ||y - h||^2 (Eq. 1, Sec. 3.1, p. 3, Fig. 1).
- Encoder: either the frozen ViT output (preferred: converges faster, cheaper) or a ResNet34
  with stride 1 in the first convolution and group norm; the ViT could not be trained from
  scratch (training collapsed) and fine-tuning it gave slots not on objects (Sec. 3.2, p. 4,
  footnote 1). No positional encoding is added before Slot Attention for ViT features; a one
  hidden-layer MLP transforms each feature first (Sec. 3.2, p. 4).
- Slot Attention follows Locatello et al. (random slot init from a learnable mean and log std,
  3 iterations, GRU + residual MLP) (Sec. 3.2, p. 4; App. E.1, p. 31).
- MLP decoder: per-slot spatial broadcast with learned positional encoding, shared MLP gives
  per-slot features and an alpha logit, softmax over slots weights the sum (Eq. 2, p. 4).
- Transformer decoder: autoregressive over patches in raster order, self-attention causal,
  cross-attention to slots; no dropout (Sec. 3.2, p. 4; App. E.1, p. 31).
- Masks for evaluation: MLP decoder alpha masks, or for the Transformer the last block's
  decoder attention over slots (found better than Slot Attention's masks), bilinearly upsampled
  and arg-maxed (Sec. 3.2, p. 4; App. D.6, p. 29).
- Metrics: FG-ARI (foreground pixels only), mBO (mean best IoU over ground-truth masks, with
  instance or class masks) (Sec. 4.1, p. 5; App. F, p. 36).
- Training: Adam, peak lr 4e-4, 10k-step warmup, exponential decay, gradient clip 1, batch 64
  (8 V100, local batch 8, 16-bit), 500k steps (250k PASCAL), 5 seeds main results (Sec. 4,
  p. 5, Table 18, p. 32).

## Assumptions

- A1: The feature targets come from a ViT (or ResNet) pretrained with self-supervision on
  ImageNet, and stay frozen during slot training (Sec. 3.1, Sec. 3.2, pp. 3-4).
- A2: The number of slots K is set per dataset (11 / 24 / 6 / 7 for MOVi-C / MOVi-E / PASCAL /
  COCO), not per image (Sec. 4.1, App. E.1, App. D.3, p. 5, p. 31, p. 25).
- A3: Objects are large relative to the patch: masks are 14x14 (patch 16 at 224 px) or 28x28
  (patch 8) and upsampled to evaluation resolution (reader's inference, Sec. 4.2, p. 8, App. E.1, p. 30).
- A4: Natural or rendered 3D images, no labels or motion used in training; evaluation uses
  ground-truth masks only (Sec. 4, Table 21, p. 5, p. 35).
- A5: Inputs are 224x224 crops (square), with an aspect-ratio-distorting resize at evaluation
  (App. E.1, App. F, p. 30, p. 36).

## Claims

- C1: On MOVi-C / MOVi-E, DINOSAUR (ViT-B/8, MLP decoder) reaches FG-ARI 68.6 / 65.1 and mBO
  39.1 / 35.5, against Slot Attention 43.8 / 45.0 and 26.2 / 24.0, SLATE 43.6 / 44.4 and
  26.5 / 23.6, block masks 43.8 / 45.4 and 27.5 / 24.3, K-Means on DINO features 48.9 / 50.2
  and 38.5 / 23.6 [A1, A2, A4, A5] (Fig. 3, p. 6, Table 4, p. 18).
- C2: On real images, with the Transformer decoder and ViT-B/16, DINOSAUR gets COCO FG-ARI 34.1,
  mBO^i 31.6, mBO^c 39.7 (7 slots) and PASCAL VOC about 24.8, 44.0, 51.2 (6 slots); Slot
  Attention is read from the charts to stay near or below the block-mask and K-Means
  baselines, and SLATE does not beat K-Means [A1, A2, A3, A4, A5] (Fig. 5, p. 7, Table 3, p. 9,
  Table 11, p. 25, Table 14, p. 27).
- C3: Against computer-vision methods it is competitive: COCO-20k CorLoc 67.2 (TokenCut 58.8),
  PASCAL object segmentation mIoU 37.2 (COMUS 50.0), COCO-Stuff 27 scene decomposition mIoU 24.0
  (STEGO 26.8); it beats STEGO on COCO-Stuff 171 (13.1 vs 10.0 re-run) [A1, A2, A3, A4, A5]
  (Table 1, p. 8, Table 7, p. 21).
- C4: Image-reconstruction targets are insufficient even with a strong encoder: a ViT-B/16
  trained from scratch diverges, and frozen or fine-tuned DINO ViT with a pixel-reconstruction
  loss gives striped masks; fine-tuning the ViT under the feature loss also gives slots that
  do not focus on objects [A2, A4] (Sec. 4.3, p. 8, Fig. 12, p. 23, Sec. 3.2, p. 4).
- C5: The self-supervised target method matters little: with a ResNet34 encoder and MLP decoder
  on COCO, DINO / MoCo-v3 / MSN / MAE targets give FG-ARI 40.9 / 40.4 / 40.7 / 37.7; supervised
  ImageNet ViT-B/16 features are worse (FG-ARI 32.3, mBO^c 31.5 vs DINO's 34.1, 39.7, with the
  Transformer decoder), and larger ViTs help [A1, A2, A4] (Table 2, p. 9, Table 11, p. 25).
- C6: A ResNet34 encoder trained from scratch is about as good as the frozen pre-trained ViT
  encoder with the same targets, but the table is mixed: FG-ARI MOVi-C 65.1 vs 67.2, COCO 40.9 vs
  40.5, PASCAL 27.4 vs 24.6 (scratch better); mBO worse for scratch on MOVi-C (29.1 vs 38.6 for
  the frozen ViT-S/8) and slightly on PASCAL (class mBO 39.2 vs 40.9), better on MOVi-E (36.5 vs
  34.1) and about equal on COCO (27.9 / 31.1 vs 27.7 / 30.9); the frozen route needs no encoder
  backward pass [A1, A2, A4] (Table 12, p. 26, Sec. 4.3, p. 8,
  App. D.2, p. 25).
- C7: The decoder sets the bias: the MLP decoder generally gives higher FG-ARI (COCO 40.5 vs 34.1,
  MOVi-C 66.0 vs 55.7; PASCAL ties at 24.6 vs 24.8; instance grouping), the Transformer higher mBO^c
  (39.7 vs 30.9 on COCO, 51.2 vs 40.9 on PASCAL; semantic
  grouping, but it splits objects in MOVi-C with excess slots) [A1, A2, A4] (Table 3, p. 9,
  Fig. 7, p. 9).
- C8: The Transformer decoder is fragile: ViT-B/8 with it collapses to one or two slots
  (FG-ARI 13.1 vs 34.1 for ViT-B/16); slot dimension 64/128 can collapse and 512 gives NaNs or
  loss spikes, also for the MLP decoder; reducing decoder capacity fixes it for 196 target tokens
  (FG-ARI 35.8) or the 384-d ViT-S/8 (34.3), but 441 tokens stays poor and unstable (20.1 +- 9.8);
  the MLP decoder is robust except at 512 [A1, A2] (Table 15, p. 29,
  Fig. 17, p. 29, App. D.4-D.5, pp. 28-29).
- C9: Number of slots: the best K differs by dataset and metric; on PASCAL FG-ARI is highest at 4
  slots (29.6; 20.5 at 9, not monotonic: 19.1 at 7) while class mBO peaks at 6 (51.2); on MOVi-E 11 slots
  beat 24 in FG-ARI for the trained models (DINOSAUR ViT-B/8 79.3 vs 65.1) but mBO goes the other
  way (32.7 vs 35.5; ViT-S/8 29.7 vs 34.1; Slot Attention 16.3 vs 24.0; block masks 14.7 vs 24.3),
  SLATE's mBO also rises (16.6 vs 23.6) and DINO K-Means reverses (FG-ARI 50.1 vs 50.2, mBO 35.2
  vs 23.6), so the Table 13 caption's "all methods perform better with less slots" holds for FG-ARI
  of the trained models only;
  too few slots group objects while too many split parts; Slot Attention fails at all K
  tested [A2, A4] (Fig. 14, p. 27, Table 13, p. 27, Table 14, p. 27, Fig. 13, p. 26).
- C10: Changing K at test time is mostly robust (changes of a few points of FG-ARI or mBO);
  gains appear when the trained K matched the dataset badly, drops when the new K does not
  suit the model [A2] (Fig. 16, p. 28, App. D.3.2, p. 28).
- C11: Slot representations are more useful than Slot Attention's for object property
  prediction on COCO: top-1 class accuracy "25% higher" than Slot Attention's (the chart
  shows about 0.57-0.61 vs 0.33), similar x and better y R^2; a one-hidden-layer MLP probe beats a
  linear probe slightly [A1, A2, A4] (Fig. 9, p. 20, App. B.3, pp. 19-20).
- C12: Video methods trained on MOVi do not beat the image-based model when evaluated per frame:
  STEVE 44.3 / 44.5 FG-ARI, SAVi++ (unconditional, image or flow reconstruction) 10.4-30.0 [A4]
  (Table 4, p. 18, App. B.1, p. 18).
- C13: On KITTI (9 slots, 1242x375 evaluated in four 375x375 windows) FG-ARI is 70.3 and mBO
  19.4 (Bao et al.: 47.1 FG-ARI); small background objects are merged with non-objects, so mBO
  is low while FG-ARI is high [A1, A2, A3] (Table 5, p. 19, App. B.2, p. 19).
- C14: Decoder attention masks beat Slot Attention masks for the Transformer decoder on every
  metric (COCO FG-ARI 34.1 vs 31.7, object-segmentation mIoU 13.9 vs 12.0) [A1, A2]
  (Table 16, p. 29).
- C15: The model groups instances, not categories, on MOVi: results do not change when each MOVi-C
  image holds only same-category objects (FG-ARI 68.6) or duplicates of one object (68.1)
  [A4] (Table 17, p. 30).
- C16: STEGO run on MOVi clusters objects poorly (FG-ARI 15.6-20.1, mBO 11.5-24.1), supporting the
  need for instance-level benchmarks [A4] (Table 9, p. 22, App. C.3, pp. 22-23).

## Implementation notes

- Training hyperparameters per dataset (steps, batch 64, lr 4e-4, warmup 10k, decay half-life
  100k, D_feat 768, slot dim 128 / 256 / 32, slot MLP hidden 512 / 1024 / 128, decoder MLP hidden
  1024 / 2048, 4-layer decoders, 8 heads and MLP 3072 for the Transformer) (source: Table 18, p. 32).
- ViT: timm `vit_*_patch{8,16}_224_dino`, last block output without final layer norm, CLS removed;
  224x224 inputs give 196 (patch 16) or 784 (patch 8) tokens; bicubic resize otherwise (source:
  App. E.1, p. 30).
- Fine-tuning ablation: encoder lr 4e-5 against 4e-4 for slots and decoder (source: App. E.1, p. 31).
- Probe protocol: slots to linear or one-hidden-layer MLP (256 units, leaky ReLU 0.01), Adam lr
  1e-3 halved every 2000 steps, batch 64, 15000 steps, 10000 train and 1000 val COCO images, 6
  largest objects, Hungarian matching of predictions to targets, CE for class and MSE for x/y
  (source: App. B.3, p. 19, App. E.1, p. 32).
- Clustering for semantic segmentation: K-means on mask-weighted ViT block-9 features (block 12
  for MoCo-v3 and MAE), 105 clusters PASCAL, 172 COCO, 20 restarts (source: App. C.2, p. 22).
- Code: github.com/amazon-science/object-centric-learning-framework, "will be made available",
  not checked (source: Reproducibility Statement, p. 10).
- Augmentation: random horizontal flip; random crop on PASCAL and KITTI, centre crop on COCO
  (source: Table 18, p. 32).

## Limitations / open questions

- Mask resolution is 14x14 (or 28x28), so object segmentation trails methods that add a
  segmentation network at full resolution (Sec. 4.2, p. 8).
- Semantic vs instance grouping is unresolved, and a fixed slot count is often inappropriate;
  how to choose granularity dynamically is open (Sec. 5, p. 9).
- Only a first look at downstream use (property prediction); robustness to shifts is not studied
  (Sec. 5, p. 9, App. B.3, p. 20).
- Diversity of scale is hard: KITTI's many small objects are merged (App. B.2, p. 19).
- Reader's questions: all K tested are at most 24 and objects span at most about 23 per image;
  at 100-256 tiny sprites per frame the one-hidden-layer MLP decoder and fixed K are untested.
  The frozen ViT is natural-image pretrained (A1); whether DINO features separate flat 2D sprites
  is not examined. Pages 38-43 (Fig. 21-26, qualitative examples) were not read in detail.

## Related

- uses [[locatello2020slot]]: the Slot Attention grouping module.
- extends [[kipf2022conditional]]: reuses its modified ResNet34 encoder; DINOSAUR needs no conditioning or motion.
- uses [[he2021masked]]: MAE is one of the four target-feature methods compared (worst of them, Table 2).
- related [[yoon2023investigation]]: tests pretrained slot models as RL encoders; DINOSAUR is the pretrained-feature slot variant for real images.
- related [[cheng2022masked]]: mask set prediction with matching is the supervised counterpart of unsupervised slot masks.

## Experiments

<!-- kb:begin experiments -->
- [2026-11-28-object-encoder](../../experiments/2026-11-28-object-encoder/results.md): C4 inconclusive, C9 inconclusive
- [2026-11-29-object-encoder-x4b](../../experiments/2026-11-29-object-encoder-x4b/results.md): C4 inconclusive, C9 inconclusive
- [2026-11-30-object-encoder-x4c](../../experiments/2026-11-30-object-encoder-x4c/plan.md) (proposed): tests C1
<!-- kb:end experiments -->
